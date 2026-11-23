#!/usr/bin/env python3
"""Validate an AMASS-style SMPL-X recording (as written by smplx_recorder / smplx_offline).

usage: python tools/check_npz.py file.npz [--stamps file_stamps.npy] [--expect-frames N]
Prints one JSON line (errors make "ok" false, warnings do not) and exits with 0 if ok, 1 otherwise.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SPECS = {  # key: (shape with None = N, dtype kind/name, required value)
    'gender': ((), 'U', 'neutral'), 'surface_model_type': ((), 'U', 'smplx'),
    'mocap_frame_rate': ((), 'f', None), 'mocap_time_length': ((), 'f', None),
    'trans': ((None, 3), 'f', None), 'poses': ((None, 165), 'f', None), 'betas': ((16,), 'f', None),
    'num_betas': ((), 'i', 16), 'root_orient': ((None, 3), 'f', None), 'pose_body': ((None, 63), 'f', None),
    'pose_hand': ((None, 90), 'f', None), 'pose_jaw': ((None, 3), 'f', None), 'pose_eye': ((None, 6), 'f', None),
}
# poses layout: root 0:3, body 3:66, jaw 66:69, eyes 69:75, hands 75:165
SLICES = {'root_orient': slice(0, 3), 'pose_body': slice(3, 66), 'pose_jaw': slice(66, 69), 'pose_eye': slice(69, 75),
          'pose_hand': slice(75, 165)}


def geodesic_deg(rotvecs):
    """rotvecs (N,J,3) -> angles (N-1,J) in degrees between consecutive frames."""
    n, j, _ = rotvecs.shape
    q = Rotation.from_rotvec(rotvecs.reshape(-1, 3)).as_quat().reshape(n, j, 4)
    dots = np.abs((q[1:] * q[:-1]).sum(-1)).clip(0, 1)
    return np.degrees(2 * np.arccos(dots))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz', type=Path)
    ap.add_argument('--stamps', type=Path)
    ap.add_argument('--expect-frames', type=int)
    args = ap.parse_args()
    errors, warnings = [], []
    d = np.load(args.npz, allow_pickle=False)
    n = None
    for key, (shape, kind, req) in SPECS.items():
        if key not in d.files:
            errors.append(f'missing key {key}')
            continue
        a = d[key]
        if key == 'poses':
            n = a.shape[0] if a.ndim == 2 else None
        ok_shape = (a.shape[1:] == shape[1:] and a.ndim == len(shape)) if shape and shape[0] is None else a.shape == shape
        if not ok_shape:
            errors.append(f'shape mismatch {key}: expected {shape} got {a.shape}')
        if a.dtype.kind != kind or (kind == 'f' and a.dtype != np.float64) or (kind == 'i' and a.dtype != np.int64):
            errors.append(f'dtype mismatch {key}: got {a.dtype}')
        if req is not None and a.shape == () and a.item() != req:
            errors.append(f'value mismatch {key}: expected {req} got {a.item()}')
    for key in d.files:
        a = d[key]
        if a.dtype.kind == 'f' and not np.isfinite(a).all():
            errors.append(f'nan/inf in {key}')
    # first the (N,..) arrays must agree on N
    if n is not None:
        for key, sl in SLICES.items():
            if key in d.files and d[key].ndim == 2 and d[key].shape[0] == n and 'poses' in d.files and d['poses'].shape[1] == 165:
                if not np.allclose(d['poses'][:, sl], d[key], atol=1e-9):
                    errors.append(f'poses[:, {sl.start}:{sl.stop}] != {key}')
            elif key in d.files and d[key].ndim == 2 and d[key].shape[0] != n:
                errors.append(f'frame count mismatch in {key}')
        if 'trans' in d.files and d['trans'].shape[0] != n:
            errors.append('frame count mismatch in trans')
    fps = float(d['mocap_frame_rate']) if 'mocap_frame_rate' in d.files else float('nan')
    if n and 'mocap_time_length' in d.files and fps > 0 and abs(float(d['mocap_time_length']) - n / fps) > 1e-6 * max(n / fps, 1e-9):
        errors.append('mocap_time_length != N / mocap_frame_rate')
    if args.expect_frames is not None and n != args.expect_frames:
        errors.append(f'frame count {n} != expected {args.expect_frames}')

    gaps, max_gap = 0, None
    sp = args.stamps or args.npz.with_name(args.npz.stem + '_stamps.npy')
    if sp.exists() and n:
        st = np.load(sp)
        if len(st) != n:
            errors.append(f'stamps length {len(st)} != frames {n}')
        elif n > 2:
            dt = np.diff(st)
            if not (dt > 0).all():
                errors.append('timestamps not strictly increasing')
            else:
                med = float(np.median(dt))
                if abs(fps - 1 / med) > 0.05 * fps:
                    errors.append(f'mocap_frame_rate {fps:.2f} differs >5% from 1/median(dt) = {1 / med:.2f}')
                big = dt > 1.5 * med
                gaps, max_gap = int(big.sum()), float(dt.max())
    elif args.stamps:
        errors.append(f'stamps file {sp} not found')

    stats = dict(max_joint_step_deg=None, frames_over_60deg=None, max_trans_step_m=None, trans_min=None, trans_max=None, max_finger_deg=None)
    if n and n > 1 and 'poses' in d.files and d['poses'].shape[1] == 165 and np.isfinite(d['poses']).all():
        p = d['poses']
        step = geodesic_deg(p[:, 0:66].reshape(n, 22, 3))                                   # root + 21 body joints
        stats['max_joint_step_deg'] = round(float(step.max()), 1)
        stats['frames_over_60deg'] = int((step.max(1) > 60).sum())
        if stats['frames_over_60deg']:
            warnings.append(f'{stats["frames_over_60deg"]} frames with a joint rotating more than 60 deg in one frame')
        fing = np.degrees(np.linalg.norm(p[:, 75:165].reshape(n, 30, 3), axis=2))
        stats['max_finger_deg'] = round(float(fing.max()), 1)
        if stats['max_finger_deg'] > 130:
            warnings.append(f'finger joint rotation up to {stats["max_finger_deg"]} deg')
    if n and n > 1 and 'trans' in d.files and np.isfinite(d['trans']).all() and d['trans'].ndim == 2:
        tr = d['trans']
        jump = np.linalg.norm(np.diff(tr, axis=0), axis=1).max()
        stats['max_trans_step_m'] = round(float(jump), 3)
        stats['trans_min'], stats['trans_max'] = tr.min(0).round(3).tolist(), tr.max(0).round(3).tolist()
        if jump > 0.3:
            warnings.append(f'translation jumps {jump:.2f} m in one frame')
    out = dict(file=str(args.npz), frames=n, fps=None if fps != fps else round(fps, 3),
               duration_s=float(d['mocap_time_length']) if 'mocap_time_length' in d.files else None,
               ok=not errors, errors=errors, warnings=warnings, gaps=gaps, max_gap_s=max_gap, **stats)
    print(json.dumps(out))
    sys.exit(0 if not errors else 1)


if __name__ == '__main__':
    main()
