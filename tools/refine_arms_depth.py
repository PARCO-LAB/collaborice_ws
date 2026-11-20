"""Offline depth refinement of the shoulders/elbows/wrists of a recorded Multi-HMR SMPL-X sequence.

usage (project venv): python tools/refine_arms_depth.py rec.npz depth_aligned.npy --out refined.npz [--lowpass 8]
(depth: colour-aligned uint16 mm video, one frame per recorded frame, from tools/align_depth.py)

The same processing runs inside the `smplx_offline` node; this script is for recordings made earlier. Method and validation:
human_smplx_estimator/arm_refine.py and data/analysis/report.md.
"""
import argparse
import os
import sys

import numpy as np
import smplx
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'human_smplx_estimator'))
from human_smplx_estimator import arm_refine as ar  # noqa: E402
from human_smplx_estimator.amass import R_CAM_TO_AMASS  # noqa: E402
from human_smplx_estimator.filters import lowpass_npz  # noqa: E402
from human_smplx_estimator.utils import find_multihmr  # noqa: E402


def fk_arm_joints(models_dir, poses, trans, betas, chunk=250):
    bm = smplx.create(models_dir, 'smplx', gender='neutral', use_pca=False, flat_hand_mean=True, num_betas=16, batch_size=1)
    f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    P, T, b = f(poses), f(trans), f(betas)
    out = []
    for a in range(0, len(P), chunk):
        p, t = P[a:a + chunk], T[a:a + chunk]
        n = len(p)
        with torch.no_grad():
            o = bm(betas=b[None].repeat(n, 1), expression=torch.zeros(n, 10), global_orient=p[:, :3], body_pose=p[:, 3:66],
                   jaw_pose=p[:, 66:69], leye_pose=p[:, 69:72], reye_pose=p[:, 72:75], left_hand_pose=p[:, 75:120],
                   right_hand_pose=p[:, 120:165], transl=t)
        out.append(o.joints.numpy()[:, ar.SMPLX_IDX])
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('npz', help='AMASS-style SMPL-X recording (smplx_recorder / smplx_offline output)')
    p.add_argument('depth', help='colour-aligned depth video (N,480,848) uint16 mm')
    p.add_argument('--out', required=True)
    p.add_argument('--fx', type=float, default=611.0980); p.add_argument('--fy', type=float, default=610.0275)
    p.add_argument('--cx', type=float, default=431.4244); p.add_argument('--cy', type=float, default=247.8771)
    p.add_argument('--w-sh', type=float, default=ar.DEFAULT_W[0])
    p.add_argument('--w-el', type=float, default=ar.DEFAULT_W[1])
    p.add_argument('--w-wr', type=float, default=ar.DEFAULT_W[2])
    p.add_argument('--med', type=int, default=9)
    p.add_argument('--iters', type=int, default=300)
    p.add_argument('--lowpass', type=float, default=0.0, help='zero-phase low-pass cut-off (Hz) applied to the result, 0 = off')
    p.add_argument('--stamps', help='per-frame timestamps (default <npz stem>_stamps.npy) used by --lowpass')
    a = p.parse_args()

    base = dict(np.load(a.npz))
    dep = np.load(a.depth, mmap_mode='r')
    n = len(base['poses'])
    assert len(dep) == n, 'depth video must have one frame per recorded frame'
    models_dir = find_multihmr() + '/models'
    jc = fk_arm_joints(models_dir, base['poses'], base['trans'], base['betas']) @ R_CAM_TO_AMASS   # camera frame
    K = (a.fx, a.fy, a.cx, a.cy)
    dz = np.full((n, 6), np.nan)
    sp = np.full((n, 6), np.nan)
    for f in range(n):
        dz[f], sp[f] = ar.measure_joint_depth(np.asarray(dep[f]), jc[f], K)
    targets, good = ar.offline_targets(jc, dz, sp, (a.w_sh, a.w_el, a.w_wr), a.med)
    print('usable depth measurements per joint:', dict(zip(ar.JN, good.mean(0).round(2))))
    new = ar.ik_offline(base, targets, models_dir, iters=a.iters)
    if a.lowpass > 0:
        spath = a.stamps or os.path.splitext(a.npz)[0] + '_stamps.npy'
        stamps = np.load(spath) if os.path.exists(spath) else np.arange(n) / float(base['mocap_frame_rate'])
        new = lowpass_npz(new, stamps, a.lowpass)
    np.savez(a.out, **new)
    print('saved', a.out)


if __name__ == '__main__':
    main()
