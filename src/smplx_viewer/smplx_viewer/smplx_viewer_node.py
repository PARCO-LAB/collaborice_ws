"""Render the SMPL-X bodies published on /human_smplx (custom_msg/SmplxArray) with COMETH-viewer's SceneSMPL.

ROS runs in a background thread and only keeps the newest message; the raylib window (and every GL call)
stays on the main thread, which re-poses the meshes whenever a new message has arrived. All persons of a message
go through one batched SMPL-X forward + normals on `device` (batched_smplx.py); only the GL upload is per person.

Frames: the message is in the camera optical frame (x right, y down, z forward, metres, `transl` = pelvis
position). The viewer is Y-up: everything is rotated by R = the smallest rotation that takes diag(1, -1, -1) @ n onto +Y,
n being the floor normal fitted on the aligned depth image (floor.py, in the ROS thread every `floor_period` s), or
R = Rx(-camera_tilt_deg) @ diag(1, -1, -1) without depth. The real camera sits at the origin looking along -z, which is
also where the default orbit camera looks from.

Floor contact (`ground_contact`, display only, the messages are not changed): each body is moved vertically so that its
lowest foot vertex lies on the floor (y = 0): at least one foot touches it, none floats or sinks into it. Without it,
all bodies share one floor `camera_height` m (or the depth plane's distance) below the camera, or the EMA of the lowest
vertex when neither is known.
"""
import os
import threading
import time

import numpy as np
import rclpy
import torch
from pyray import Color, Vector3
from raylib import UpdateMeshBuffer, ffi
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image

from custom_msg.msg import SmplxArray

from .batched_smplx import NUM_BETAS, PARAM_SIZES, BatchedSmplx, create_body_model, pad_rows
from .dynamic_viewer import SceneSMPL, SceneText, Viewer
from .floor import FloorEstimator, plane_from_camera, viewer_rotation

FOOT_JOINTS = (7, 8, 10, 11)      # SMPL-X left/right ankle and foot: their vertices are the contact candidates
PALETTE = [Color(0, 121, 241, 255), Color(230, 41, 55, 255), Color(0, 158, 47, 255), Color(255, 161, 0, 255),
           Color(135, 60, 190, 255), Color(0, 182, 190, 255), Color(211, 176, 131, 255), Color(255, 109, 194, 255)]


# name -> default (all are ROS parameters)
PARAMS = {
    'topic': '/human_smplx',
    'smplx_model': '',            # '' -> SMPLX_NEUTRAL.npz of the Multi-HMR clone
    'device': 'cuda',             # batched SMPL-X forward; falls back to cpu without CUDA
    'width': 1280,
    'height': 720,
    'fullscreen': False,          # start in (borderless) full screen; F11 / Alt+Enter toggle, ESC leaves it
    'fps': 30,
    'min_score': 0.0,
    'max_persons': 8,
    'timeout': 1.0,               # s without messages before the bodies are hidden
    'ground_contact': True,       # lowest foot of every body on the floor (display only)
    'depth_topic': '/camera/camera/aligned_depth_to_color/image_raw',   # floor plane from depth; '' = off
    'camera_info_topic': '/camera/camera/color/camera_info',
    'floor_period': 1.0,          # s between floor fits on the depth image
    'camera_tilt_deg': 0.0,       # pitch of the RGB-D camera, > 0 looking down (without depth; prior with depth)
    'camera_height': 0.0,         # m above the floor; <= 0: estimate from the lowest vertex (without contact and depth)
    'floor_alpha': 0.05,          # EMA of the estimated floor height
    'follow': True,               # orbit camera target follows the people
    'camera_distance': 4.0,
    'camera_azimuth': 0.0,        # 0: look from the real camera's side
    'camera_altitude': 0.3,
    'show_info': True,
    'record_video': False,
    'video_path': 'smplx_viewer.mp4',
    'stats_period': 10.0,         # s between timing logs, 0 = off
}


def default_model_path():
    """SMPLX_NEUTRAL.npz of the Multi-HMR clone used by human_smplx_estimator (see README)."""
    try:
        from human_smplx_estimator.utils import find_multihmr
        return os.path.join(find_multihmr(), 'models', 'smplx', 'SMPLX_NEUTRAL.npz')
    except ImportError:
        return ''


def depth_to_mm(msg):
    """sensor_msgs/Image 16UC1 (mm) or 32FC1 (m) -> (H,W) depth in mm, or None for other encodings."""
    if msg.encoding in ('16UC1', 'mono16'):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        return a.byteswap() if msg.is_bigendian else a
    if msg.encoding == '32FC1':
        a = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        return np.nan_to_num(a * 1000.0, nan=0.0, posinf=0.0)
    return None


class MeshSMPL(SceneSMPL):
    """SceneSMPL whose vertices and normals are computed outside (batched), only uploaded here."""

    def set_geometry(self, verts, normals):
        v = np.ascontiguousarray(verts, dtype=np.float32)
        n = np.ascontiguousarray(normals, dtype=np.float32)
        self.lowest_y = float(v[:, 1].min())
        UpdateMeshBuffer(self.model.meshes[0], 0, ffi.cast('void *', v.ctypes.data), v.nbytes, 0)
        UpdateMeshBuffer(self.model.meshes[0], 2, ffi.cast('void *', n.ctypes.data), n.nbytes, 0)


class SmplxSubscriber(Node):
    def __init__(self):
        super().__init__('smplx_viewer')
        self.p = {name: self.declare_parameter(name, value).value for name, value in PARAMS.items()}

        self._lock = threading.Lock()
        self._latest = None
        self._recv_time = 0.0
        self._count = 0
        self.create_subscription(SmplxArray, self.p['topic'], self._callback, QoSProfile(depth=1))

        # floor plane: fitted here, in the ROS thread, so the render loop never waits for it
        self.plane, self._K, self._last_fit = None, None, -np.inf
        if self.p['depth_topic']:
            self.floor = FloorEstimator(up=plane_from_camera(1.0, self.p['camera_tilt_deg'])[0])
            self.create_subscription(CameraInfo, self.p['camera_info_topic'], self._info, qos_profile_sensor_data)
            self.create_subscription(Image, self.p['depth_topic'], self._depth, qos_profile_sensor_data)

    def _info(self, msg):
        self._K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def _depth(self, msg):
        now = time.monotonic()
        if self._K is None or now - self._last_fit < self.p['floor_period']:
            return
        self._last_fit = now
        depth = depth_to_mm(msg)
        if depth is None:
            self.get_logger().warning(f'depth encoding {msg.encoding!r} not supported, no floor fit', once=True)
            return
        plane = self.floor.update(depth, self._K)
        if plane is not None:
            if self.plane is None:
                tilt = np.degrees(np.arctan2(-plane[0][2], -plane[0][1]))
                self.get_logger().info(f'floor from depth: camera {plane[1]:.2f} m above it, tilt {tilt:.1f} deg')
            with self._lock:
                self.plane = plane

    def _callback(self, msg):
        with self._lock:
            self._latest = msg
            self._recv_time = time.monotonic()
            self._count += 1

    def take(self):
        """(newest message or None if already taken, time since last message, total messages received, floor plane)."""
        with self._lock:
            msg, self._latest = self._latest, None
            return msg, time.monotonic() - self._recv_time, self._count, self.plane


class SmplxScene:
    """Pool of mesh entities (one per person slot) posed by one batched SMPL-X forward per message."""

    def __init__(self, viewer, p, log):
        path = p['smplx_model'] or default_model_path()
        if not os.path.isfile(path):
            raise FileNotFoundError(f'SMPL-X model not found: {path!r} (set the smplx_model parameter)')
        # CPU model: builds the initial mesh of each entity; the batched copy lives on `device`.
        self.body_model = create_body_model(path)
        device = p['device']
        if device.startswith('cuda') and not torch.cuda.is_available():
            log.warning('CUDA not available, SMPL-X runs on the CPU')
            device = 'cpu'
        self.smplx = BatchedSmplx(self.body_model, device)
        self.smplx.warmup()
        log.info(f'SMPL-X on {device}')
        self.viewer, self.p, self.log = viewer, p, log
        w = self.body_model.lbs_weights.detach().cpu().numpy()
        self.foot_ids = np.nonzero(w[:, list(FOOT_JOINTS)].sum(1) > 0.5)[0]   # soles, heels, toes of both feet
        self.set_floor(plane_from_camera(max(p['camera_height'], 0.0), p['camera_tilt_deg']), from_depth=False)
        self.pool, self.shown = [], set()
        self.floor_y = -p['camera_height'] if p['camera_height'] > 0 else None
        self.target = None

    def set_floor(self, plane, from_depth=True):
        """Orient the viewer on the floor normal; with a depth plane also take its height (camera at the origin)."""
        self.R = viewer_rotation(plane[0])
        self.rot_R = Rotation.from_matrix(self.R)
        if from_depth:
            self.floor_y = -plane[1]

    def _entity(self, i):
        while len(self.pool) <= i:
            self.pool.append(MeshSMPL(self.viewer.basicShader, smpl_model=self.body_model, model_type='smplx',
                                      auto_floor=False))
        return self.pool[i]

    def _show(self, n):
        for i, ent in enumerate(self.pool):
            if i < n and i not in self.shown:
                self.viewer.add_entity(ent)
                self.shown.add(i)
            elif i >= n and i in self.shown:
                self.viewer.remove_entity(ent)
                self.shown.discard(i)

    def hide_all(self):
        self._show(0)

    def unload_hidden(self):
        """Viewer.close() only unloads the entities it holds."""
        for i, ent in enumerate(self.pool):
            if i not in self.shown:
                ent.unload()

    def update(self, msg, plane=None):
        """Pose the meshes from a message; returns (n persons, s in SMPL-X + normals, s in GL upload)."""
        if plane is not None:
            self.set_floor(plane)
        persons = [q for q in msg.persons if q.score >= self.p['min_score']][:self.p['max_persons']]
        if not persons:
            self._show(0)
            return 0, 0.0, 0.0

        t0 = time.perf_counter()
        prm = {k: pad_rows([getattr(q, k) for q in persons], w) for k, w in PARAM_SIZES.items()}
        pelvises = pad_rows([q.transl for q in persons], 3).astype(np.float64) @ self.R.T
        orient = self.rot_R * Rotation.from_rotvec(prm['global_orient'].astype(np.float64))
        prm['global_orient'] = orient.as_rotvec().astype(np.float32)
        prm['transl'] = (pelvises - self.smplx.pelvis_rest(prm['betas'][:, :NUM_BETAS])).astype(np.float32)
        verts, normals = self.smplx(prm)
        t1 = time.perf_counter()
        for i, q in enumerate(persons):
            ent = self._entity(i)
            ent.color = PALETTE[q.person_id % len(PALETTE)]
            ent.set_geometry(verts[i], normals[i])
        timing = (t1 - t0, time.perf_counter() - t1)
        self._show(len(persons))

        if self.p['ground_contact']:
            lift = -verts[:, self.foot_ids, 1].min(axis=1)       # lowest foot of each body onto y = 0
        else:
            if plane is None and self.p['camera_height'] <= 0:
                low = min(self.pool[i].lowest_y for i in range(len(persons)))
                a = self.p['floor_alpha']
                self.floor_y = low if self.floor_y is None else (1 - a) * self.floor_y + a * low
            lift = np.full(len(persons), -self.floor_y)
        for i in range(len(persons)):
            self.pool[i].position = Vector3(0.0, float(lift[i]), 0.0)

        if self.p['follow']:
            c = np.mean(pelvises + lift[:, None] * [0.0, 1.0, 0.0], axis=0)
            self.target = c if self.target is None else 0.9 * self.target + 0.1 * c
            self.viewer.camera_target = Vector3(*(float(v) for v in self.target))
        return len(persons), *timing


def main(args=None):
    rclpy.init(args=args)
    node = SmplxSubscriber()
    p = node.p
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    viewer = scene = None
    try:
        viewer = Viewer(p['width'], p['height'], title=b'SMPL-X viewer', target_fps=p['fps'],
                        record_video=p['record_video'], video_path=p['video_path'],
                        camera_target=Vector3(0.0, 1.0, -2.5), camera_distance=p['camera_distance'],
                        camera_azimuth=p['camera_azimuth'], camera_altitude=p['camera_altitude'],
                        fullscreen=p['fullscreen'])
        scene = SmplxScene(viewer, p, node.get_logger())
        info = SceneText('', 10, 10, 20, Color(40, 40, 40, 255))
        viewer.add_entity(info)
        threading.Thread(target=spin, daemon=True).start()
        node.get_logger().info(f"Listening on {p['topic']}")

        n_persons, rate, last_count, last_t = 0, 0.0, 0, time.monotonic()
        stats, frames, stats_t = [], 0, time.monotonic()
        while viewer.is_running() and rclpy.ok():
            msg, age, count, plane = node.take()
            if msg is not None:
                n_persons, t_smplx, t_upload = scene.update(msg, plane)
                stats.append((n_persons, t_smplx, t_upload))
            elif age > p['timeout'] and scene.shown:
                scene.hide_all()
                n_persons = 0
            now = time.monotonic()
            if now - last_t >= 1.0:
                rate, last_count, last_t = (count - last_count) / (now - last_t), count, now
            if p['show_info']:
                status = f'{rate:.1f} Hz, {n_persons} person(s)' if count else 'waiting for messages'
                info.update(f"{p['topic']}: {status}")
            viewer.render()
            frames += 1
            if p['stats_period'] > 0 and now - stats_t >= p['stats_period']:
                if stats:
                    n, ts, tu = np.mean(stats, axis=0)
                    node.get_logger().info(
                        f'{len(stats) / (now - stats_t):.1f} msg/s, {frames / (now - stats_t):.1f} fps, '
                        f'{n:.1f} persons: smplx {ts * 1e3:.1f} ms + upload {tu * 1e3:.1f} ms per message')
                stats, frames, stats_t = [], 0, now
    except KeyboardInterrupt:
        pass
    finally:
        if scene is not None:
            scene.unload_hidden()
        if viewer is not None:
            viewer.close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
