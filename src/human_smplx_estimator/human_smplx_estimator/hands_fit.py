"""Refine fingers and wrists with 2D hand landmarks (MediaPipe), starting from the WiLoR pose. Offline, whole sequence.

WiLoR gives plausible 3D hand poses but its 2D alignment is only moderate on small hands; MediaPipe landmarks are accurate in 2D but
cannot give a 3D pose alone (depth/curl ambiguity). The fit keeps the WiLoR rotations as a prior (a Gaussian penalty on the change,
sigma_f for fingers and sigma_w for the wrist) and moves them to reproject onto the MediaPipe landmarks (robust loss), with temporal
smoothness. Validated on h0t0 (data/analysis/report.md): 2D error 10.2/6.4 px -> 1.7/2.6 px, and, independent of MediaPipe, left-hand
surface agreement with the RealSense depth 52% -> 82%.
"""
import numpy as np
import torch
import smplx
from scipy.spatial.transform import Rotation

from .amass import R_CAM_TO_AMASS as RC

# SMPL-X joint indices (127-joint output) matching the MediaPipe landmarks 0..20, per side
WRIST = {'L': 20, 'R': 21}


def mp_correspondence(side):
    b = 25 if side == 'L' else 40
    t0 = 66 if side == 'L' else 71
    s, m = [WRIST[side]], [0]
    for j0, tip, m0 in ((b, t0 + 1, 5), (b + 3, t0 + 2, 9), (b + 9, t0 + 3, 13), (b + 6, t0 + 4, 17), (b + 12, t0, 1)):
        for k in range(3):
            s.append(j0 + k)
            m.append(m0 + k)
        s.append(tip)
        m.append(m0 + 3)
    return np.array(s), np.array(m)


def fit_hands_2d(base, lm, K, models_dir, sigma_px=4.0, sig_f=0.25, sig_w=0.15, w_smooth=20.0, iters=150, chunk=1500,
                 device='cuda'):
    """base: AMASS-style dict (poses (T,165), trans, betas, root_orient). lm: (T,2,21,>=2) MediaPipe pixels [left, right], NaN if
    missing. K = (fx,fy,cx,cy). Returns a new dict with the wrists and fingers updated."""
    dev = torch.device(device)
    bm = smplx.create(models_dir, 'smplx', gender='neutral', use_pca=False, flat_hand_mean=True, num_betas=16, batch_size=1).to(dev)
    f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    betas = f32(base['betas'])[None]
    with torch.no_grad():
        j0 = bm(betas=betas, expression=torch.zeros(1, 10, device=dev)).joints[0, 0].cpu().numpy()
    go_c = f32((Rotation.from_matrix(RC.T) * Rotation.from_rotvec(base['root_orient'])).as_rotvec())
    tr_c = f32(((base['trans'] + j0) @ RC) - j0)
    poses = np.array(base['poses'], dtype=np.float64)
    corr = {s: mp_correspondence(s) for s in 'LR'}
    out = poses.copy()
    for a in range(0, len(poses), chunk):
        sl = slice(a, min(len(poses), a + chunk))
        P = f32(poses[sl])
        n = len(P)
        body0, lh0, rh0, jaw, eye = P[:, 3:66], P[:, 75:120], P[:, 120:165], P[:, 66:69], P[:, 69:75]
        d_w = torch.zeros(n, 2, 3, device=dev, requires_grad=True)
        d_f = torch.zeros(n, 2, 45, device=dev, requires_grad=True)
        ref = f32(np.nan_to_num(lm[sl][:, :, :, :2]))
        valid = f32(~np.isnan(lm[sl][:, :, :, 0]))
        opt = torch.optim.Adam([d_w, d_f], lr=0.01)
        iw = {s: (WRIST[s] - 1) * 3 for s in 'LR'}
        for _ in range(iters):
            opt.zero_grad()
            body = body0.clone()
            for k, s in enumerate('LR'):
                body[:, iw[s]:iw[s] + 3] = body0[:, iw[s]:iw[s] + 3] + d_w[:, k]
            J = bm(betas=betas.expand(n, -1), expression=torch.zeros(n, 10, device=dev), global_orient=go_c[sl], body_pose=body,
                   jaw_pose=jaw, leye_pose=eye[:, :3], reye_pose=eye[:, 3:], left_hand_pose=lh0 + d_f[:, 0],
                   right_hand_pose=rh0 + d_f[:, 1], transl=tr_c[sl]).joints
            loss2d = 0
            for k, s in enumerate('LR'):
                si, mi = corr[s]
                pts = J[:, si]
                uv = torch.stack([K[0] * pts[..., 0] / pts[..., 2] + K[2], K[1] * pts[..., 1] / pts[..., 2] + K[3]], -1)
                e = (uv - ref[:, k][:, mi]).norm(dim=-1)
                loss2d = loss2d + ((e ** 2 / (e ** 2 + sigma_px ** 2)) * valid[:, k][:, mi]).sum() / n
            prior = (d_f ** 2).sum() / sig_f ** 2 / n + (d_w ** 2).sum() / sig_w ** 2 / n
            allp = torch.cat([d_f.reshape(n, -1), d_w.reshape(n, -1)], 1)
            smooth = ((allp[2:] - 2 * allp[1:-1] + allp[:-2]) ** 2).sum() / n if n > 2 else 0 * prior
            (10 * loss2d + 0.5 * prior + w_smooth * smooth).backward()
            opt.step()
        dw, df = d_w.detach().cpu().numpy(), d_f.detach().cpu().numpy()
        for k, s in enumerate('LR'):
            i = 3 + iw[s]
            out[sl, i:i + 3] += dw[:, k]
        out[sl, 75:120] += df[:, 0]
        out[sl, 120:165] += df[:, 1]
    new = dict(base)
    new['poses'], new['pose_body'], new['pose_hand'] = out, out[:, 3:66], out[:, 75:165]
    return new
