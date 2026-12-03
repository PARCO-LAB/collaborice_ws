"""Offline SMPL-X estimator: maximum precision, no frame loss.

Every frame that reaches the node is queued (unbounded) and processed sequentially with the large model, so a slow GPU only
makes the run longer. Per frame it stores the Multi-HMR parameters, the joints and the depth measurements at shoulder/elbow/
wrist. At the end (Ctrl+C, or `idle_timeout` seconds after the last frame) each tracked person is refined as a whole sequence:
shared betas (median) -> centred median of the depth corrections -> batched IK with temporal smoothness -> zero-phase low-pass
-> AMASS-style .npz (+ `_stamps.npy`, and the unrefined `_raw.npz`). One file per tracked person.
Use `ros2 bag play --rate` (or tools/bag_feeder.py --rate) low enough that the middleware does not drop messages; the node
reports timestamp gaps it can detect.
"""
import os
import queue
import threading
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node

from . import arm_refine as ar
from .amass import PelvisRest, amass_dict, assemble_poses, cam_to_amass
from .filters import lowpass_npz
from .hands import MediaPipeHands, WiLoRHands, apply_hands_sequence, assign_landmarks, hand_boxes, to_smplx
from .hands_fit import fit_hands_2d
from .multihmr_wrapper import MultiHMRRunner
from .ros_common import intrinsics, make_inputs, stamp_seconds
from .tracker import Tracker
from .utils import find_multihmr


class SmplxOffline(Node):
    def __init__(self):
        super().__init__('smplx_offline')
        d = self.declare_parameter
        d('model_name', 'multiHMR_896_L')
        d('det_thresh', 0.3)
        d('nms_kernel_size', 3)
        d('rgb_topic', '/camera/camera/color/image_raw')
        d('info_topic', '/camera/camera/color/camera_info')
        d('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        d('use_depth', True)
        d('output', 'smplx_offline.npz')
        d('save_raw', True)
        d('idle_timeout', 0.0)            # seconds after the last frame before finishing; 0 = only on Ctrl+C
        d('queue_depth', 2000)            # middleware subscription depth: frames beyond it would be lost
        d('sync_slop', 0.02)
        d('hold_on_miss', True)
        d('min_track_frames', 30)
        d('median_window', 9)
        d('w_shoulder', ar.DEFAULT_W[0])
        d('w_elbow', ar.DEFAULT_W[1])
        d('w_wrist', ar.DEFAULT_W[2])
        d('ik_iters', 300)
        d('lowpass_hz', 8.0)              # 0 = off
        d('fps', 0.0)                     # 0 = from timestamps
        d('save_patches', True)           # keep 21x21 depth patches around the arm joints in <output>_records.pkl (for re-tuning)
        d('depth_recenter', True)         # shift the whole body along the viewing ray by the sequence-wide depth bias measured at the shoulders
        d('main_only', False)             # save only the track with most frames (the main subject)
        d('use_hands', True)              # WiLoR fingers + wrist (needs the wilor clone, see README)
        d('hands_fp16', False)
        d('wrist_max_deg', 110.0)
        d('hands_refine', True)           # refine fingers/wrists with MediaPipe 2D landmarks (needs mediapipe, see README)
        d('hands_fit_sigma_f', 0.25)      # prior strength on the finger rotations (rad): smaller = closer to WiLoR
        g = lambda n: self.get_parameter(n).value
        self.p = {n: g(n) for n in ('det_thresh', 'nms_kernel_size', 'use_depth', 'output', 'save_raw', 'idle_timeout',
                                    'hold_on_miss', 'min_track_frames', 'median_window', 'w_shoulder', 'w_elbow',
                                    'w_wrist', 'ik_iters', 'lowpass_hz', 'fps', 'use_hands', 'hands_fp16', 'wrist_max_deg', 'hands_refine', 'hands_fit_sigma_f', 'main_only', 'save_patches', 'depth_recenter')}
        self.runner = MultiHMRRunner(g('model_name'), device='cuda', log=self.get_logger().info)
        self.hands = None
        if self.p['use_hands']:
            try:
                self.hands = WiLoRHands(fp16=self.p['hands_fp16'], log=self.get_logger().info)
            except Exception as e:
                self.get_logger().warning(f'hands disabled: {e}')
        self.mp = None
        if self.hands is not None and self.p['hands_refine']:
            try:
                self.mp = MediaPipeHands()
            except Exception as e:
                self.get_logger().warning(f'MediaPipe refinement disabled: {e}')
        self.models_dir = find_multihmr() + '/models'
        self.pelvis_rest = PelvisRest(f'{self.models_dir}/smplx/SMPLX_NEUTRAL.npz')
        self.tracker = Tracker(max_dist=0.8, max_missed=10 ** 6)
        self.bridge = CvBridge()
        self.q = queue.Queue()
        self.subs, self.sync = make_inputs(self, self.on_frame, g('rgb_topic'), g('info_topic'), g('depth_topic'),
                                           self.p['use_depth'], slop=g('sync_slop'), queue=g('queue_depth'),
                                           qos_depth=int(g('queue_depth')))
        self.stamps = []                  # per processed frame
        self.data = {}                    # track id -> {frame index: record}
        self.K = None
        self.received = 0
        self.last_rx = None
        self.stop = threading.Event()
        self.done = threading.Event()
        self.worker = threading.Thread(target=self.loop)
        self.worker.start()
        self.create_timer(1.0, self.check_idle)
        self.get_logger().info(f'Offline SMPL-X ({g("model_name")}, depth={self.p["use_depth"]}) -> {self.p["output"]}')

    def on_frame(self, rgb, info, depth):
        self.received += 1
        self.last_rx = time.time()
        self.q.put((rgb, info, depth))

    def check_idle(self):
        it = self.p['idle_timeout']
        if it > 0 and self.last_rx and time.time() - self.last_rx > it and self.q.empty() and not self.stop.is_set():
            self.get_logger().info('idle timeout reached: finishing')
            self.stop.set()
        if self.done.is_set():
            raise SystemExit  # unwinds rclpy.spin in main()

    # ---------------------------------------------------------------- per-frame inference (sequential, nothing dropped)
    def loop(self):
        n = 0
        while True:
            try:
                rgb, info, depth_msg = self.q.get(timeout=0.5)
            except queue.Empty:
                if self.stop.is_set():
                    break
                continue
            bgr = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
            k, K = intrinsics(info)
            self.K = K
            persons = self.runner.infer(bgr, k, self.p['det_thresh'], self.p['nms_kernel_size'])
            tracks = self.tracker.update([p['pelvis'] for p in persons])
            depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough') if depth_msg is not None else None
            idx = len(self.stamps)
            self.stamps.append(stamp_seconds(rgb.header))
            hand_out = self.hand_estimates(bgr, persons, K)
            mp_lm = (assign_landmarks(self.mp.detect(bgr), [p['j3d'] for p in persons], K) if self.mp is not None and persons
                     else np.full((len(persons), 2, 21, 3), np.nan, dtype=np.float32))
            for i, (p, tr, hd) in enumerate(zip(persons, tracks, hand_out)):
                rec = dict(rot=p['rotvec'], betas=p['betas'], pelvis=p['pelvis'], j6=p['j3d'][ar.SMPLX_IDX], score=p['score'], hand=hd,
                           mp=mp_lm[i])
                rec['dz'], rec['sp'] = ar.measure_joint_depth(depth, rec['j6'], K) if depth is not None else (np.full(6, np.nan),) * 2
                if depth is not None and self.p['save_patches']:
                    rec['patch'] = ar.joint_patches(depth, rec['j6'], K)
                self.data.setdefault(tr.id, {})[idx] = rec
            n += 1
            if n % 100 == 0:
                self.get_logger().info(f'{n} frames processed, {self.q.qsize()} queued')
        self.get_logger().info(f'{n} frames processed; refining {len(self.data)} track(s)...')
        try:
            self.finalize()
        finally:
            self.done.set()

    def hand_estimates(self, bgr, persons, K):
        """WiLoR for every person of the frame (one batch): list of {'L': (R_wrist_world, fingers) or None, 'R': ...}."""
        out = [{'L': None, 'R': None} for _ in persons]
        if self.hands is None or not persons:
            return out
        boxes, owners = [], []
        for i, p in enumerate(persons):
            b, ok = hand_boxes(p['j3d'], K, bgr.shape)
            for k, side in enumerate('LR'):
                if ok[k]:
                    boxes.append(b[k])
                    owners.append((i, side))
        if boxes:
            res = self.hands.infer(bgr, np.stack(boxes), np.array([s == 'R' for _, s in owners]))
            for (i, side), h in zip(owners, res):
                r_w, fingers = to_smplx(h, side, K)
                out[i][side] = (r_w, fingers.reshape(-1))
        return out

    # ---------------------------------------------------------------- whole-sequence refinement
    def finalize(self):
        stamps = np.array(self.stamps)
        if len(stamps) > 2:
            dt = np.diff(stamps)
            gaps = int((dt > 1.5 * np.median(dt)).sum())
            self.get_logger().info(f'{len(stamps)} frames, {gaps} timestamp gap(s) > 1.5x median dt (possible lost frames), '
                                   f'max gap {dt.max():.3f} s')
        out = self.p['output']
        stem = os.path.splitext(os.path.expanduser(out))[0]
        os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
        import pickle
        with open(stem + '_records.pkl', 'wb') as fh:       # per-frame data, so a failed refinement does not lose the run
            pickle.dump(dict(stamps=stamps, data=self.data, K=self.K), fh)
        tracks = {t: f for t, f in self.data.items() if len(f) >= self.p['min_track_frames']}
        if self.p['main_only'] and tracks:
            main = max(tracks, key=lambda t: len(tracks[t]))
            merged = merge_tracks(tracks, main)
            self.get_logger().info(f'main_only: keeping track {main} ({len(tracks[main])} frames) of {len(tracks)}'
                                   + (f', merged with fragments {merged[1]} -> {len(merged[0])} frames' if merged[1] else ''))
            tracks = {main: merged[0]}
        multi = len(tracks) > 1
        for tid, frames in tracks.items():
            path = f'{stem}_id{tid}.npz' if multi else stem + '.npz'
            try:
                self.save_track(tid, frames, stamps, path)
            except Exception as e:
                self.get_logger().error(f'track {tid} refinement failed ({e!r}); the raw sequence and {stem}_records.pkl were saved')

    def save_track(self, tid, frames, stamps, path):
        first, last = min(frames), max(frames)
        idxs = np.arange(first, last + 1)
        valid = np.array([i in frames for i in idxs])
        if not self.p['hold_on_miss']:
            idxs, valid = idxs[valid], valid[valid]
        recs, prev = [], None
        for i in idxs:
            prev = frames.get(i, prev)           # hold the last pose on frames without detection
            recs.append(prev)
        ts = stamps[idxs]
        rot = np.stack([r['rot'] for r in recs]).reshape(len(recs), 53, 3)
        betas = np.median(np.stack([r['betas'] for r in recs]), axis=0)
        fps = self.p['fps'] or 1.0 / float(np.median(np.diff(ts)))

        def make_base(pelvis):
            go_a, trans_a = cam_to_amass(rot[:, 0], pelvis, betas, self.pelvis_rest)
            poses = assemble_poses(go_a, rot[:, 1:22].reshape(-1, 63), rot[:, 52], rot[:, 22:52].reshape(-1, 90))
            return amass_dict(poses, trans_a, betas, fps)

        pelvis = np.stack([r['pelvis'] for r in recs])
        base = make_base(pelvis)
        if self.p['save_raw']:
            np.savez(os.path.splitext(path)[0] + '_raw.npz', **base)
        new = base
        if self.p['use_depth']:
            w = (self.p['w_shoulder'], self.p['w_elbow'], self.p['w_wrist'])
            j6 = np.stack([r['j6'] for r in recs])
            dz, sp = np.stack([r['dz'] for r in recs]), np.stack([r['sp'] for r in recs])
            if self.p['depth_recenter'] and 'patch' in recs[0]:
                patches = np.stack([r['patch'] for r in recs])
                off = ar.body_depth_offset(patches, j6)
                self.get_logger().info(f'track {tid}: body depth bias measured at the shoulders: {off * 100:+.1f} cm')
                if abs(off) > 0.02:                   # translate the whole body along the pelvis ray; the image projection is unchanged
                    shift = pelvis * (off / pelvis[:, 2:3])
                    pelvis, j6 = pelvis + shift, j6 + shift[:, None]
                    base = make_base(pelvis)
                    res = [ar.measure_from_patches(patches[k], j6[k]) for k in range(len(recs))]
                    dz, sp = np.stack([r[0] for r in res]), np.stack([r[1] for r in res])
            targets, good = ar.offline_targets(j6, dz, sp, w, self.p['median_window'])
            self.get_logger().info(f'track {tid}: usable depth measurements per joint {dict(zip(ar.JN, good.mean(0).round(2)))}')
            new = ar.ik_offline(base, targets, self.models_dir, iters=int(self.p['ik_iters']))
        if self.hands is not None:
            poses = apply_hands_sequence(new['poses'], rot[:, 0], [r['hand'] for r in recs], self.p['wrist_max_deg'])
            n_ok = {s: int(sum(r['hand'][s] is not None for r in recs)) for s in 'LR'}
            self.get_logger().info(f'track {tid}: hands from WiLoR on {n_ok} of {len(recs)} frames (rest held / Multi-HMR)')
            new = dict(new)
            new['poses'], new['pose_body'], new['pose_hand'] = poses, poses[:, 3:66], poses[:, 75:165]
        if self.p['lowpass_hz'] > 0:
            new = lowpass_npz(new, ts, self.p['lowpass_hz'])
        if self.mp is not None:
            lm = np.stack([r['mp'] for r in recs])
            seen = {s: float(np.isfinite(lm[:, k, 0, 0]).mean().round(2)) for k, s in enumerate('LR')}
            self.get_logger().info(f'track {tid}: refining hands with MediaPipe landmarks (frames with a detection {seen})')
            new = fit_hands_2d(new, lm, self.K, self.models_dir, sig_f=self.p['hands_fit_sigma_f'])
            if self.p['lowpass_hz'] > 0:
                new = lowpass_npz(new, ts, self.p['lowpass_hz'])
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, **new)
        np.save(os.path.splitext(path)[0] + '_stamps.npy', ts)
        self.get_logger().info(f'saved track {tid}: {len(recs)} frames ({int(valid.sum())} detected) @ {fps:.1f} fps -> {path}')


def merge_tracks(tracks, main, max_overlap=0.05, max_jump=0.5):
    """Fragments of the main subject (the tracker loses a person that is not detected for a while, or alternates between two ids on
    nearly identical detections) are merged into the main track: a fragment qualifies when it shares (almost) no frame with the track
    (a person cannot be two tracks at once) and its pelvis stays within max_jump metres (median) of the main track's pelvis at the
    nearest frame in time. Returns (frames dict, merged ids)."""
    frames = dict(tracks[main])
    merged = []
    for tid in sorted((t for t in tracks if t != main), key=lambda t: -len(tracks[t])):
        other = tracks[tid]
        overlap = sum(i in frames for i in other) / len(other)
        if overlap > max_overlap:
            continue
        ids = np.array(sorted(frames))
        pel = np.stack([frames[int(i)]['pelvis'] for i in ids])
        oi = np.array(sorted(other))
        pos = np.clip(np.searchsorted(ids, oi), 1, len(ids) - 1)
        near = np.where(np.abs(ids[pos - 1] - oi) <= np.abs(ids[pos] - oi), pos - 1, pos)
        dist = np.linalg.norm(np.stack([other[int(i)]['pelvis'] for i in oi]) - pel[near], axis=1)
        if np.median(dist) <= max_jump:
            frames.update({i: r for i, r in other.items() if i not in frames})
            merged.append(tid)
    return frames, merged


def main(args=None):
    rclpy.init(args=args)
    node = SmplxOffline()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException, SystemExit):
        pass
    finally:
        node.get_logger().info(f'stopping: draining {node.q.qsize()} queued frame(s) before saving...')
        node.stop.set()
        node.worker.join()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
