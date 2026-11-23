"""Depth-assisted refinement of shoulder/elbow/wrist of Multi-HMR SMPL-X estimates. No ROS imports.

Idea (validated against Vicon on h0t0, see data/analysis/report.md): Multi-HMR's lateral position of the arm joints is
good but its depth is not. Read the RealSense depth at each projected joint, add a skin-to-joint offset, correct the
joint depth along the same viewing ray, then make the SMPL-X arm rotations agree (fixed bone lengths).
  * offline: temporal median (centred) + batched torch IK with temporal smoothness (`ik_offline`)
  * real time: causal median + closed-form IK per frame (`CausalArmRefiner`, `arm_ik`)
Joint order everywhere: R_shoulder, L_shoulder, R_elbow, L_elbow, R_wrist, L_wrist.
"""
from collections import deque

import numpy as np
from scipy.signal import medfilt
from scipy.spatial.transform import Rotation

JN = ['R_shoulder', 'L_shoulder', 'R_elbow', 'L_elbow', 'R_wrist', 'L_wrist']
SMPLX_IDX = [17, 16, 19, 18, 21, 20]
RAD = np.array([0.045, 0.045, 0.04, 0.04, 0.03, 0.03])   # skin -> joint centre offsets (m)
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]  # SMPL-X body joints 0..21
# per side: collar, shoulder, elbow, wrist joint ids; indices of the shoulder/elbow/wrist in JN order
SIDES = {'R': dict(chain=(14, 17, 19, 21), jn=(0, 2, 4)), 'L': dict(chain=(13, 16, 18, 20), jn=(1, 3, 5))}
DEFAULT_W = (0.5, 0.8, 0.8)   # blend of the measured depth correction: shoulder, elbow, wrist


def weights(w=DEFAULT_W):
    return np.array([w[0], w[0], w[1], w[1], w[2], w[2]])


def measure_joint_depth(depth, joints_cam, K, win=4, band=0.12, min_pix=8):
    """depth: (H,W) uint16 millimetres aligned to colour (0 = invalid); joints_cam (6,3) in metres; K = (fx,fy,cx,cy).
    Returns dz (6,) = measured surface depth + joint offset - joint z (nan if not measurable), spread (6,) in metres."""
    fx, fy, cx, cy = K
    h, w = depth.shape
    dz = np.full(6, np.nan)
    spread = np.full(6, np.nan)
    for j in range(6):
        x, y, z0 = joints_cam[j]
        if z0 <= 0.1:
            continue
        ui, vi = int(round(fx * x / z0 + cx)), int(round(fy * y / z0 + cy))
        if not (0 <= ui < w and 0 <= vi < h):
            continue
        p = depth[max(vi - win, 0):vi + win + 1, max(ui - win, 0):ui + win + 1].astype(np.float32).ravel() / 1000.0
        p = p[(p > 0) & (np.abs(p - z0) < band)]
        if len(p) < min_pix:
            continue
        m = np.median(p)
        dz[j] = m + RAD[j] - z0
        spread[j] = 1.4826 * np.median(np.abs(p - m))
    return dz, spread


def joint_patches(depth, joints_cam, K, half=10):
    """(6, 2*half+1, 2*half+1) uint16 depth patches (mm, 0 = invalid or outside the image) centred on the projected joints, so that
    measure_from_patches can re-tune the depth measurement later without the images."""
    fx, fy, cx, cy = K
    h, w = depth.shape
    out = np.zeros((6, 2 * half + 1, 2 * half + 1), np.uint16)
    for j in range(6):
        x, y, z0 = joints_cam[j]
        if z0 <= 0.1:
            continue
        ui, vi = int(round(fx * x / z0 + cx)), int(round(fy * y / z0 + cy))
        v0, v1, u0, u1 = max(vi - half, 0), min(vi + half + 1, h), max(ui - half, 0), min(ui + half + 1, w)
        if v0 >= v1 or u0 >= u1:
            continue
        out[j, v0 - (vi - half):v1 - (vi - half), u0 - (ui - half):u1 - (ui - half)] = depth[v0:v1, u0:u1]
    return out


def measure_from_patches(patches, joints_cam, win=4, band=0.12, min_pix=8):
    """Same result as measure_joint_depth, computed from joint_patches() (win <= half)."""
    half = patches.shape[1] // 2
    dz = np.full(6, np.nan)
    spread = np.full(6, np.nan)
    for j in range(6):
        z0 = joints_cam[j][2]
        if z0 <= 0.1:
            continue
        p = patches[j, half - win:half + win + 1, half - win:half + win + 1].astype(np.float32).ravel() / 1000.0
        p = p[(p > 0) & (np.abs(p - z0) < band)]
        if len(p) < min_pix:
            continue
        m = np.median(p)
        dz[j] = m + RAD[j] - z0
        spread[j] = 1.4826 * np.median(np.abs(p - m))
    return dz, spread


def body_depth_offset(patches, j6, joints=(0, 1), band=0.4, max_spread=0.03, min_frames=30):
    """Sequence-wide depth bias of the monocular body (m, positive = the body is really farther): median over frames of the surface depth
    measured at the shoulders (wide search band) + skin offset - predicted depth. Multi-HMR can be off by 15-20 cm for a whole sequence,
    which is more than the +-12 cm acceptance band of the per-joint measurements. Returns 0 when too few frames are measurable."""
    vals = []
    for k in range(len(patches)):
        dz, sp = measure_from_patches(patches[k], j6[k], band=band)
        vals.extend(dz[j] for j in joints if np.isfinite(dz[j]) and sp[j] < max_spread)
    return float(np.median(vals)) if len(vals) >= min_frames else 0.0


def _ray_targets(Jc, z):
    return Jc / Jc[..., 2:3] * z[..., None]


def offline_targets(Jc, dz, spread, w=DEFAULT_W, med=9, max_spread=0.03):
    """Jc (N,6,3) camera-frame Multi-HMR joints; dz/spread (N,6). Centred temporal median, interpolation over rejected frames."""
    n = len(Jc)
    good = np.isfinite(dz) & (spread < max_spread)
    t = np.arange(n)
    dzf = np.zeros_like(dz)
    for j in range(6):
        g = good[:, j]
        dzf[:, j] = np.interp(t, t[g], dz[g, j]) if g.sum() > 10 else 0.0
        dzf[:, j] = medfilt(dzf[:, j], med)
    return _ray_targets(Jc, Jc[:, :, 2] + weights(w) * dzf), good


class CausalArmRefiner:
    """Per-person causal state: median of the last `window` depth corrections, held when a measurement is rejected."""

    def __init__(self, w=DEFAULT_W, window=5, max_spread=0.03):
        self.w, self.max_spread = weights(w), max_spread
        self.buf = [deque(maxlen=window) for _ in range(6)]

    def targets(self, Jc, dz, spread):
        z = np.empty(6)
        for j in range(6):
            if np.isfinite(dz[j]) and spread[j] < self.max_spread:
                self.buf[j].append(dz[j])
            d = float(np.median(self.buf[j])) if self.buf[j] else 0.0
            z[j] = Jc[j, 2] + self.w[j] * d
        return _ray_targets(Jc, z)


# ------------------------------------------------------------------ closed-form IK (real time)
def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _rot_from_to(a, b, max_deg=60.0):
    a, b = _unit(a), _unit(b)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return np.eye(3)
    ang = min(np.arctan2(s, float(a @ b)), np.radians(max_deg))
    return Rotation.from_rotvec(axis / s * ang).as_matrix()


def world_rotations(global_orient, body_pose):
    """Camera-frame world rotation matrices (22,3,3) of the SMPL-X body joints."""
    loc = Rotation.from_rotvec(np.asarray(body_pose, dtype=np.float64).reshape(21, 3)).as_matrix()
    root = Rotation.from_rotvec(np.asarray(global_orient, dtype=np.float64)).as_matrix()
    world = np.empty((22, 3, 3))
    world[0] = root
    for k in range(1, 22):
        world[k] = world[PARENTS[k]] @ loc[k - 1]
    return world


def arm_ik(global_orient, body_pose, j3d, targets, collar_max_deg=20.0):
    """Move shoulders/elbows/wrists of a Multi-HMR pose towards `targets` (6,3, JN order) in the camera frame.
    Minimal rotations about the collar, shoulder and elbow keep the original twist and the bone lengths.
    j3d: (>=22,3) camera-frame posed SMPL-X joints. Returns the new body_pose (63,)."""
    world = world_rotations(global_orient, body_pose)
    loc = Rotation.from_rotvec(np.asarray(body_pose, dtype=np.float64).reshape(21, 3)).as_matrix()
    for side in SIDES.values():
        ic, i_s, i_e, i_w = side['chain']
        js, je, jw = side['jn']
        C, S, E, W = j3d[ic], j3d[i_s], j3d[i_e], j3d[i_w]
        # collar: bring the shoulder onto its target direction
        D1 = _rot_from_to(S - C, targets[js] - C, collar_max_deg)
        S1, E1, W1 = C + D1 @ (S - C), C + D1 @ (E - C), C + D1 @ (W - C)
        # shoulder: upper arm towards the elbow target
        D2 = _rot_from_to(E1 - S1, targets[je] - S1)
        E2 = S1 + np.linalg.norm(E1 - S1) * _unit(D2 @ (E1 - S1))
        W2 = S1 + D2 @ (W1 - S1)
        # elbow: forearm towards the wrist target
        D3 = _rot_from_to(W2 - E2, targets[jw] - E2)
        Wc = D1 @ world[ic]
        Ws = D2 @ D1 @ world[i_s]
        We = D3 @ D2 @ D1 @ world[i_e]
        loc[ic - 1] = world[PARENTS[ic]].T @ Wc
        loc[i_s - 1] = Wc.T @ Ws
        loc[i_e - 1] = Ws.T @ We
    return Rotation.from_matrix(loc).as_rotvec().reshape(63)


# ------------------------------------------------------------------ offline IK (torch, whole sequence)
def ik_offline(base, targets, models_dir, iters=300, w_prior=0.05, w_smooth=2.0, device='cuda'):
    """base: AMASS-style dict (poses, trans, betas, root_orient...) in the AMASS Z-up frame; targets (N,6,3) camera frame.
    Optimises collar/shoulder/elbow rotations; returns a new AMASS dict with updated poses/pose_body."""
    import torch
    import smplx
    from .amass import R_CAM_TO_AMASS as R

    dev = torch.device(device)
    bm = smplx.create(models_dir, 'smplx', gender='neutral', use_pca=False, flat_hand_mean=True, num_betas=16,
                      batch_size=1).to(dev)
    f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    betas = f32(base['betas'])[None]
    n = len(base['poses'])
    with torch.no_grad():
        j0 = bm(betas=betas, expression=torch.zeros(1, 10, device=dev)).joints[0, 0].cpu().numpy()
    go_c = (Rotation.from_matrix(R.T) * Rotation.from_rotvec(base['root_orient'])).as_rotvec()
    tr_c = ((base['trans'] + j0) @ R) - j0
    poses = base['poses']
    go0, tr0, bp0 = f32(go_c), f32(tr_c), f32(poses[:, 3:66])
    jaw, eye, hands = f32(poses[:, 66:69]), f32(poses[:, 69:75]), f32(poses[:, 75:165])
    mask = torch.zeros(21, 3, device=dev)
    for j in (13, 14, 16, 17, 18, 19):
        mask[j - 1] = 1
    d = torch.zeros(n, 21, 3, device=dev, requires_grad=True)
    target = f32(targets)
    opt = torch.optim.Adam([d], lr=0.01)
    for _ in range(iters):
        opt.zero_grad()
        o = bm(betas=betas.expand(n, -1), expression=torch.zeros(n, 10, device=dev), global_orient=go0,
               body_pose=bp0 + (d * mask).reshape(n, 63), jaw_pose=jaw, leye_pose=eye[:, :3], reye_pose=eye[:, 3:],
               left_hand_pose=hands[:, :45], right_hand_pose=hands[:, 45:], transl=tr0)
        data = (((o.joints[:, SMPLX_IDX] - target) * 100.0) ** 2).sum(-1).mean()  # 10 mm noise scale
        dm = (d * mask).reshape(n, 63)
        smooth = (dm[2:] - 2 * dm[1:-1] + dm[:-2]).pow(2).sum(1).mean() if n > 2 else 0 * data
        (data + w_prior * 100 * dm.pow(2).sum(1).mean() + w_smooth * 100 * smooth).backward()
        opt.step()
    bp_new = (bp0 + (d * mask).reshape(n, 63)).detach().cpu().numpy()
    new = dict(base)
    new['poses'] = poses.copy()
    new['poses'][:, 3:66] = bp_new
    new['pose_body'] = bp_new
    return new
