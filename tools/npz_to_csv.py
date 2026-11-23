#!/usr/bin/env python3
"""AMASS-style SMPL-X npz (+ <name>_stamps.npy) -> CSV with the world position of the 3D keypoints.

usage: python tools/npz_to_csv.py DIR_OR_NPZ [...] [--out-dir DIR]
Columns: time, <joint>:x, <joint>:y, <joint>:z, ... (55 SMPL-X joints from forward kinematics, metres, AMASS world frame, Z up;
time in seconds from the first frame, from the stamps file or mocap_frame_rate). The CSV is written next to each npz (same stem).
"""
import argparse
import os
import sys

import numpy as np
import torch
import smplx
from smplx.joint_names import JOINT_NAMES

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'human_smplx_estimator'))
from human_smplx_estimator.utils import find_multihmr  # noqa: E402

N_JOINTS = 55


def world_joints(bm, d, dev, chunk=250):
    f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
    P, T, b = f(d['poses']), f(d['trans']), f(d['betas'])
    out = []
    for a in range(0, len(P), chunk):
        p, t = P[a:a + chunk], T[a:a + chunk]
        n = len(p)
        with torch.no_grad():
            o = bm(betas=b[None].repeat(n, 1), expression=torch.zeros(n, 10, device=dev), global_orient=p[:, :3], body_pose=p[:, 3:66],
                   jaw_pose=p[:, 66:69], leye_pose=p[:, 69:72], reye_pose=p[:, 72:75], left_hand_pose=p[:, 75:120],
                   right_hand_pose=p[:, 120:165], transl=t)
        out.append(o.joints[:, :N_JOINTS].cpu().numpy())
    return np.concatenate(out)


def convert(bm, npz, dev, out_dir=None):
    d = np.load(npz)
    n = len(d['poses'])
    sp = npz[:-4] + '_stamps.npy'
    if os.path.exists(sp) and len(np.load(sp)) == n:
        t = np.load(sp)
        t = t - t[0]
    else:
        t = np.arange(n) / float(d['mocap_frame_rate'])
    j = world_joints(bm, d, dev)
    header = 'time,' + ','.join(f'{name}:{c}' for name in JOINT_NAMES[:N_JOINTS] for c in 'xyz')
    out = os.path.join(out_dir, os.path.basename(npz)[:-4] + '.csv') if out_dir else npz[:-4] + '.csv'
    tmp = out + '.part'
    with open(tmp, 'w') as f:
        np.savetxt(f, np.column_stack([t, j.reshape(n, -1)]), delimiter=',', header=header, comments='', fmt=['%.6f'] + ['%.5f'] * (3 * N_JOINTS))
    os.replace(tmp, out)
    return out, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--out-dir', help='write all CSVs here instead of next to the npz')
    a = ap.parse_args()
    files = []
    for p in a.paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f.endswith('.npz'))
        else:
            files.append(p)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bm = smplx.create(find_multihmr() + '/models', 'smplx', gender='neutral', use_pca=False, flat_hand_mean=True, num_betas=16, batch_size=1).to(dev)
    for i, f in enumerate(files, 1):
        out, n = convert(bm, f, dev, a.out_dir)
        print(f'[{i}/{len(files)}] {out} ({n} frames)', flush=True)


if __name__ == '__main__':
    main()
