"""Render the SMPL-X bodies published on /human_smplx (custom_msg/SmplxArray) with COMETH-viewer's SceneSMPL.

ROS runs in a background thread and only keeps the newest message; the raylib window (and every GL call)
stays on the main thread, which re-poses the meshes whenever a new message has arrived. All persons of a message
go through one batched SMPL-X forward + normals on `device` (batched_smplx.py); only the GL upload is per person.

Frames: the message is in the camera optical frame (x right, y down, z forward, metres, `transl` = pelvis
position). The viewer is Y-up, so everything is rotated by R = Rx(-camera_tilt_deg) @ diag(1, -1, -1): the real
camera sits at the origin looking along -z, which is also where the default orbit camera looks from. The
floor (y = 0) is placed `camera_height` metres below the camera, or estimated from the lowest vertex when
`camera_height` <= 0.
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
from rclpy.qos import QoSProfile
from scipy.spatial.transform import Rotation

from custom_msg.msg import SmplxArray

from .batched_smplx import NUM_BETAS, PARAM_SIZES, BatchedSmplx, create_body_model, pad_rows
from .dynamic_viewer import SceneSMPL, SceneText, Viewer

PALETTE = [Color(0, 121, 241, 255), Color(230, 41, 55, 255), Color(0, 158, 47, 255), Color(255, 161, 0, 255),
           Color(135, 60, 190, 255), Color(0, 182, 190, 255), Color(211, 176, 131, 255), Color(255, 109, 194, 255)]


# name -> default (all are ROS parameters)
PARAMS = {
    'topic': '/human_smplx',
    'smplx_model': '',            # '' -> SMPLX_NEUTRAL.npz of the Multi-HMR clone
    'device': 'cuda',             # batched SMPL-X forward; falls back to cpu without CUDA
    'width': 1280,
    'height': 720,
    'fps': 30,
    'min_score': 0.0,
    'max_persons': 8,
    'timeout': 1.0,               # s without messages before the bodies are hidden
    'camera_tilt_deg': 0.0,       # pitch of the RGB-D camera, > 0 looking down
    'camera_height': 0.0,         # m above the floor; <= 0: estimate from the lowest vertex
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


def camera_to_viewer(tilt_deg):
    """Optical camera frame -> Y-up viewer frame; tilt_deg > 0 when the camera looks down."""
    return Rotation.from_euler('x', -tilt_deg, degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])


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

    def _callback(self, msg):
        with self._lock:
            self._latest = msg
            self._recv_time = time.monotonic()
            self._count += 1

    def take(self):
        """(newest message or None if already taken, time since last message, total messages received)."""
        with self._lock:
            msg, self._latest = self._latest, None
            return msg, time.monotonic() - self._recv_time, self._count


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
            log.warn('CUDA not available, SMPL-X runs on the CPU')
            device = 'cpu'
        self.smplx = BatchedSmplx(self.body_model, device)
        self.smplx.warmup()
        log.info(f'SMPL-X on {device}')
        self.viewer, self.p, self.log = viewer, p, log
        self.R = camera_to_viewer(p['camera_tilt_deg'])
        self.rot_R = Rotation.from_matrix(self.R)
        self.pool, self.shown = [], set()
        self.floor_y = -p['camera_height'] if p['camera_height'] > 0 else None
        self.target = None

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

    def update(self, msg):
        """Pose the meshes from a message; returns (n persons, s in SMPL-X + normals, s in GL upload)."""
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

        if self.p['camera_height'] <= 0:
            low = min(self.pool[i].lowest_y for i in range(len(persons)))
            a = self.p['floor_alpha']
            self.floor_y = low if self.floor_y is None else (1 - a) * self.floor_y + a * low
        for i in range(len(persons)):
            self.pool[i].position = Vector3(0.0, -self.floor_y, 0.0)

        if self.p['follow']:
            c = np.mean(pelvises, axis=0) + np.array([0.0, -self.floor_y, 0.0])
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
                        camera_azimuth=p['camera_azimuth'], camera_altitude=p['camera_altitude'])
        scene = SmplxScene(viewer, p, node.get_logger())
        info = SceneText('', 10, 10, 20, Color(40, 40, 40, 255))
        viewer.add_entity(info)
        threading.Thread(target=spin, daemon=True).start()
        node.get_logger().info(f"Listening on {p['topic']}")

        n_persons, rate, last_count, last_t = 0, 0.0, 0, time.monotonic()
        stats, frames, stats_t = [], 0, time.monotonic()
        while viewer.is_running() and rclpy.ok():
            msg, age, count = node.take()
            if msg is not None:
                n_persons, t_smplx, t_upload = scene.update(msg)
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
