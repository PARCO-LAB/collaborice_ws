"""Real-time SMPL-X estimator (target 30 Hz, drops frames when late).

Pipeline per frame: Multi-HMR -> pelvis tracking (stable ids) -> depth correction of shoulder/elbow/wrist (causal median +
closed-form IK) -> One Euro filtering of all rotations -> SMPL-X forward for the joints -> /human_smplx, /human_poses_smplx.
Only the newest synchronised frame is kept: if inference is slower than the camera, older frames are dropped, never queued.
"""
import threading
import time

import numpy as np
import rclpy
import torch
import smplx
from cv_bridge import CvBridge
from rclpy.node import Node

from custom_msg.msg import SkeletonArray, SmplxArray
from . import arm_refine as ar
from .amass import PelvisRest
from .filters import OneEuro, RotationOneEuro
from .hands import WiLoRHands, apply_update, hand_boxes, hand_update
from .multihmr_wrapper import MultiHMRRunner
from .ros_common import coco_skeleton, intrinsics, make_inputs, person_message, stamp_seconds
from .tracker import Tracker
from .utils import find_multihmr


class SmplxRealtime(Node):
    def __init__(self):
        super().__init__('smplx_realtime')
        d = self.declare_parameter
        d('model_name', 'multiHMR_672_S')
        d('det_thresh', 0.3)
        d('nms_kernel_size', 3)
        d('rgb_topic', '/camera/camera/color/image_raw')
        d('info_topic', '/camera/camera/color/camera_info')
        d('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        d('use_depth', True)
        d('max_hz', 30.0)                 # 0 = as fast as possible
        d('sync_slop', 0.02)
        d('median_window', 5)
        d('w_shoulder', ar.DEFAULT_W[0])
        d('w_elbow', ar.DEFAULT_W[1])
        d('w_wrist', ar.DEFAULT_W[2])
        d('one_euro_min_cutoff', 1.5)
        d('one_euro_beta', 10.0)
        d('betas_alpha', 0.05)            # EMA of the shape parameters
        d('use_hands', True)               # WiLoR fingers + wrist (needs the wilor clone, see README)
        d('hands_hz', 10.0)                # hand update rate (runs in its own thread; fingers move slowly)
        d('hands_fp16', True)
        d('wrist_max_deg', 110.0)          # reject wrist estimates bending more than this from the forearm
        d('publish_coco_skeleton', True)
        d('stats_period', 5.0)
        g = lambda n: self.get_parameter(n).value
        self.p = {n: g(n) for n in ('det_thresh', 'nms_kernel_size', 'use_depth', 'max_hz', 'median_window', 'w_shoulder',
                                    'w_elbow', 'w_wrist', 'one_euro_min_cutoff', 'one_euro_beta', 'betas_alpha',
                                    'publish_coco_skeleton', 'stats_period', 'use_hands', 'hands_hz', 'hands_fp16', 'wrist_max_deg')}
        self.device = torch.device('cuda')
        self.runner = MultiHMRRunner(g('model_name'), device='cuda', log=self.get_logger().info)
        models_dir = find_multihmr() + '/models'
        self.bm = smplx.create(models_dir, 'smplx', gender='neutral', use_pca=False, flat_hand_mean=True,
                               num_betas=16, batch_size=1).to(self.device)
        self.pelvis_rest = PelvisRest(f'{models_dir}/smplx/SMPLX_NEUTRAL.npz')
        self.tracker = Tracker()
        self.bridge = CvBridge()
        self.hands = None
        if self.p['use_hands']:
            try:
                self.hands = WiLoRHands(fp16=self.p['hands_fp16'], log=self.get_logger().info)
            except Exception as e:
                self.get_logger().warning(f'hands disabled: {e}')
        self.hand_results, self.hand_job, self.hand_event = {}, None, threading.Event()
        self.last_hand_submit, self.hand_updates, self.hand_ms = 0.0, 0, []

        self.smplx_pub = self.create_publisher(SmplxArray, '/human_smplx', 10)
        self.skeleton_pub = self.create_publisher(SkeletonArray, '/human_poses_smplx', 10)
        self.subs, self.sync = make_inputs(self, self.on_frame, g('rgb_topic'), g('info_topic'), g('depth_topic'),
                                           self.p['use_depth'], slop=g('sync_slop'))
        self.lock, self.event, self.slot = threading.Lock(), threading.Event(), None
        self.received = self.processed = 0
        self.times = []
        self.stage = {}
        self.stop = False
        self.last_stats = time.perf_counter()
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()
        if self.hands is not None:
            threading.Thread(target=self.hands_loop, daemon=True).start()
        self.get_logger().info(f'Real-time SMPL-X ({g("model_name")}, depth={self.p["use_depth"]}) waiting for frames...')

    # ---------------------------------------------------------------- input side: keep only the newest frame
    def on_frame(self, rgb, info, depth):
        with self.lock:
            self.received += 1
            self.slot = (time.perf_counter(), rgb, info, depth)
        self.event.set()

    def loop(self):
        period = 1.0 / self.p['max_hz'] if self.p['max_hz'] > 0 else 0.0
        while not self.stop:
            self.event.wait(0.2)
            with self.lock:
                item, self.slot = self.slot, None
                self.event.clear()
            if item is None:
                continue
            t0 = time.perf_counter()
            try:
                self.process(*item[1:])
            except Exception as e:  # keep the stream alive
                self.get_logger().error(f'frame failed: {e!r}')
            now = time.perf_counter()
            self.processed += 1
            self.times.append((now - item[0]) * 1000)
            self.report(now)
            if period > now - t0:
                time.sleep(period - (now - t0))

    def report(self, now):
        if now - self.last_stats < self.p['stats_period']:
            return
        dt = now - self.last_stats
        t = np.array(self.times)
        self.get_logger().info(f'{self.processed / dt:.1f} fps out, {self.received / dt:.1f} in, dropped '
                               f'{self.received - self.processed}, latency median {np.median(t):.0f} ms p95 {np.percentile(t, 95):.0f} ms | per frame ms: '
                               + ', '.join(f'{k} {np.mean(v):.1f}' for k, v in self.stage.items())
                               + (f' | hands {self.hand_updates / dt:.1f} Hz, {np.mean(self.hand_ms):.0f} ms' if self.hand_ms else ''))
        self.hand_updates, self.hand_ms = 0, []
        self.received = self.processed = 0
        self.times = []
        self.stage = {}
        self.last_stats = now

    # ---------------------------------------------------------------- hands thread (WiLoR, lower rate)
    def hands_loop(self):
        while not self.stop:
            self.hand_event.wait(0.2)
            with self.lock:
                job, self.hand_job = self.hand_job, None
                self.hand_event.clear()
            if job is None:
                continue
            t0 = time.perf_counter()
            try:
                bgr, persons, K = job
                boxes, owners = [], []
                for tid, go, body, j3d in persons:
                    b, ok = hand_boxes(j3d, K, bgr.shape)
                    for k, side in enumerate('LR'):
                        if ok[k]:
                            boxes.append(b[k])
                            owners.append((tid, side))
                if not boxes:
                    continue
                out = self.hands.infer(bgr, np.stack(boxes), np.array([s == 'R' for _, s in owners]))
                by = {}
                for (tid, side), h in zip(owners, out):
                    by.setdefault(tid, {})[side] = h
                for tid, go, body, j3d in persons:
                    if tid in by:
                        self.hand_results[tid] = (time.perf_counter(), hand_update(go, body, by[tid], K, self.p['wrist_max_deg']))
                self.hand_updates += 1
                self.hand_ms.append((time.perf_counter() - t0) * 1000)
            except Exception as e:
                self.get_logger().error(f'hands failed: {e!r}')

    # ---------------------------------------------------------------- one frame
    def new_state(self):
        c, b = self.p['one_euro_min_cutoff'], self.p['one_euro_beta']
        w = (self.p['w_shoulder'], self.p['w_elbow'], self.p['w_wrist'])
        return dict(refiner=ar.CausalArmRefiner(w, self.p['median_window']), f_rot=RotationOneEuro(c, b),
                    f_tr=OneEuro(c, b), betas=None)

    def tick(self, name, t0):
        t1 = time.perf_counter()
        self.stage.setdefault(name, []).append((t1 - t0) * 1000)
        return t1

    def process(self, rgb, info, depth_msg):
        t0 = time.perf_counter()
        bgr = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
        k, K = intrinsics(info)
        t0 = self.tick('decode', t0)
        persons = self.runner.infer(bgr, k, self.p['det_thresh'], self.p['nms_kernel_size'])
        t0 = self.tick('infer', t0)
        tracks = self.tracker.update([p['pelvis'] for p in persons])
        depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough') if depth_msg is not None else None
        t = stamp_seconds(rgb.header)

        rows, jobs = [], []
        now = time.perf_counter()
        for p, tr in zip(persons, tracks):
            if not tr.state:
                tr.state.update(self.new_state())
            st = tr.state
            rot = p['rotvec'].reshape(53, 3)
            body = rot[1:22]
            if depth is not None:
                j6 = p['j3d'][ar.SMPLX_IDX]
                dz, sp = ar.measure_joint_depth(depth, j6, K)
                body = ar.arm_ik(rot[0], body.reshape(-1), p['j3d'], st['refiner'].targets(j6, dz, sp)).reshape(21, 3)
            lh, rh = rot[22:37], rot[37:52]
            if self.hands is not None:
                jobs.append((tr.id, rot[0].copy(), body.reshape(-1).copy(), p['j3d']))
                res = self.hand_results.get(tr.id)
                if res is not None and now - res[0] < 1.0:             # latest WiLoR result, applied to the current forearm
                    b2, lf, rf = apply_update(body.reshape(-1), res[1])
                    body = b2.reshape(21, 3)
                    lh = lf.reshape(15, 3) if lf is not None else lh
                    rh = rf.reshape(15, 3) if rf is not None else rh
            allrot = np.concatenate([rot[:1], body, lh, rh, rot[52:53]])  # global, body, hands, jaw (53,3)
            allrot = st['f_rot'](allrot, t)
            pelvis = st['f_tr'](p['pelvis'], t)
            a = self.p['betas_alpha']
            st['betas'] = p['betas'] if st['betas'] is None else (1 - a) * st['betas'] + a * p['betas']
            rows.append((tr, p, allrot, pelvis, st['betas']))

        if jobs and self.hands is not None and now - self.last_hand_submit >= 1.0 / max(self.p['hands_hz'], 1e-3):
            with self.lock:
                if self.hand_job is None:                                 # skip if the hand thread is still busy
                    self.hand_job = (bgr, jobs, K)
                    self.last_hand_submit = now
            self.hand_event.set()
        t0 = self.tick('depth+ik+filter', t0)
        joints = self.forward_kinematics(rows) if rows else []
        t0 = self.tick('fk', t0)
        arr, skel = SmplxArray(), SkeletonArray()
        arr.header = skel.header = rgb.header
        for (tr, p, allrot, pelvis, betas), j in zip(rows, joints):
            arr.persons.append(person_message(rgb.header, tr.id, p['score'], betas, p['expression'], allrot[0],
                                              allrot[1:22], allrot[22:37].reshape(-1), allrot[37:52].reshape(-1),
                                              allrot[52], pelvis, j))
            if self.p['publish_coco_skeleton']:
                skel.skeletons.append(coco_skeleton(rgb.header, tr.id, j))
        self.smplx_pub.publish(arr)
        if self.p['publish_coco_skeleton']:
            self.skeleton_pub.publish(skel)
        self.tick('publish', t0)

    def forward_kinematics(self, rows):
        f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        b = len(rows)
        betas = np.zeros((b, 16))
        for i, r in enumerate(rows):
            betas[i, :min(16, len(r[4]))] = r[4][:16]
        rot = np.stack([r[2] for r in rows])                              # (b,53,3)
        transl = np.stack([r[3] - self.pelvis_rest(betas[i]) for i, r in enumerate(rows)])
        z3 = torch.zeros(b, 3, device=self.device)
        with torch.no_grad():
            o = self.bm(betas=f(betas), expression=torch.zeros(b, 10, device=self.device), global_orient=f(rot[:, 0]),
                        body_pose=f(rot[:, 1:22].reshape(b, 63)), jaw_pose=f(rot[:, 52]), leye_pose=z3, reye_pose=z3,
                        left_hand_pose=f(rot[:, 22:37].reshape(b, 45)), right_hand_pose=f(rot[:, 37:52].reshape(b, 45)),
                        transl=f(transl))
        return o.joints.cpu().numpy().astype(np.float64)


def main(args=None):
    rclpy.init(args=args)
    node = SmplxRealtime()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.stop = True
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
