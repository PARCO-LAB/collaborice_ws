"""Temporal filters for SMPL-X parameter streams. Pure numpy/scipy, no ROS."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation


class OneEuro:
    """One Euro filter (Casiez et al. 2012) for vectors of any shape. Causal."""

    def __init__(self, min_cutoff=1.5, beta=0.3, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True) if self.dx.ndim else np.abs(self.dx)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()


class RotationOneEuro:
    """One Euro filter on a set of rotations given as axis-angle (J,3): filtered as quaternions."""

    def __init__(self, min_cutoff=1.5, beta=0.3):
        self.f = OneEuro(min_cutoff, beta)
        self.prev = None

    def __call__(self, rotvec, t):
        q = Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64).reshape(-1, 3)).as_quat()
        if self.prev is not None:
            flip = (q * self.prev).sum(1) < 0
            q[flip] = -q[flip]
        self.prev = q.copy()
        qf = self.f(q, t)
        qf = qf / np.linalg.norm(qf, axis=1, keepdims=True)
        return Rotation.from_quat(qf).as_rotvec().reshape(np.asarray(rotvec).shape)


def _interp(t_src, arr, t_dst):
    flat = arr.reshape(len(arr), -1)
    return np.stack([np.interp(t_dst, t_src, flat[:, i]) for i in range(flat.shape[1])], 1).reshape(len(t_dst), *arr.shape[1:])


def lowpass_poses(poses, trans, stamps, cutoff, order=2):
    """Zero-phase Butterworth on rotations (quaternions) and translation; offline only."""
    n = len(poses)
    dt = np.median(np.diff(stamps))
    fs = 1.0 / dt
    if cutoff >= fs / 2 or n < 20:
        return poses.copy(), trans.copy()
    tu = np.arange(stamps[0], stamps[-1] + 1e-9, dt)
    sos = butter(order, cutoff, fs=fs, output='sos')
    filt = lambda x: sosfiltfilt(sos, x, axis=0)
    q = Rotation.from_rotvec(poses.reshape(-1, 3)).as_quat().reshape(n, -1, 4)
    for k in range(1, n):  # hemisphere continuity (vectorised over joints)
        flip = (q[k] * q[k - 1]).sum(1) < 0
        q[k, flip] = -q[k, flip]
    qf = filt(_interp(stamps, q, tu))
    qf /= np.linalg.norm(qf, axis=2, keepdims=True)
    qf = _interp(tu, qf, stamps)
    qf /= np.linalg.norm(qf, axis=2, keepdims=True)
    poses_f = Rotation.from_quat(qf.reshape(-1, 4)).as_rotvec().reshape(n, -1)
    return poses_f, _interp(tu, filt(_interp(stamps, trans, tu)), stamps)


def lowpass_npz(data, stamps, cutoff, order=2):
    out = dict(data)
    poses, trans = lowpass_poses(data['poses'], data['trans'], stamps, cutoff, order)
    out['poses'], out['trans'] = poses, trans
    out['root_orient'], out['pose_body'] = poses[:, :3], poses[:, 3:66]
    out['pose_jaw'], out['pose_eye'], out['pose_hand'] = poses[:, 66:69], poses[:, 69:75], poses[:, 75:165]
    return out
