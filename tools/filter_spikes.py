#!/usr/bin/env python3
"""Remove short rotation spikes (1-4 frames) from root/body joints of an AMASS-style SMPL-X .npz (fingers are not touched).

usage: python tools/filter_spikes.py in.npz out.npz [--window 9] [--thresh 35] [--passes 2]
For every joint a frame is a spike when its rotation is more than --thresh degrees away from the medoid rotation of the --window
frames centred on it (a smooth, even fast, motion is its own medoid, so it is never flagged; a spike shorter than half the window is).
Flagged frames are replaced by spherical interpolation between the nearest unflagged frames. Prints one JSON line.
`in_stamps.npy` is copied next to the output when it exists.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.transform import Rotation, Slerp


def flag_spikes(q, window, thresh_deg):
    """q (N,4) unit quaternions (sign-continuous). Returns a bool mask of spike frames."""
    n, half = len(q), window // 2
    pad = np.concatenate([np.repeat(q[:1], half, 0), q, np.repeat(q[-1:], half, 0)])
    w = sliding_window_view(pad, (window, 4))[:, 0]                          # (N, W, 4)
    dots = np.abs(np.einsum('nwc,nvc->nwv', w, w)).clip(0, 1)
    med = w[np.arange(n), np.argmin((2 * np.arccos(dots)).sum(2), axis=1)]  # medoid of each window
    d = np.degrees(2 * np.arccos(np.abs((q * med).sum(1)).clip(0, 1)))
    return d > thresh_deg


def repair(rotvec, window=9, thresh=35.0, passes=2):
    """rotvec (N,J,3) -> (repaired copy, bool mask (N,J))."""
    out, mask = rotvec.copy(), np.zeros(rotvec.shape[:2], bool)
    t = np.arange(len(rotvec))
    for j in range(rotvec.shape[1]):
        for _ in range(passes):
            q = Rotation.from_rotvec(out[:, j]).as_quat()
            for i in range(1, len(q)):                                         # sign continuity
                if (q[i] * q[i - 1]).sum() < 0:
                    q[i] = -q[i]
            bad = flag_spikes(q, window, thresh)
            if not bad.any() or bad.all():
                break
            mask[:, j] |= bad
            good = ~bad
            sl = Slerp(t[good], Rotation.from_quat(q[good]))
            out[bad, j] = sl(np.clip(t[bad], t[good][0], t[good][-1])).as_rotvec()
    return out, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inp', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--window', type=int, default=9)
    ap.add_argument('--thresh', type=float, default=35.0)
    ap.add_argument('--passes', type=int, default=2)
    args = ap.parse_args()
    d = dict(np.load(args.inp, allow_pickle=False))
    poses = d['poses'].copy()
    n = len(poses)
    rep, mask = repair(poses[:, :66].reshape(n, 22, 3), args.window, args.thresh, args.passes)
    poses[:, :66] = rep.reshape(n, 66)
    d['poses'], d['root_orient'], d['pose_body'] = poses, poses[:, :3], poses[:, 3:66]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **d)
    st = args.inp.with_name(args.inp.stem + '_stamps.npy')
    if st.exists():
        shutil.copyfile(st, args.out.with_name(args.out.stem + '_stamps.npy'))
    print(json.dumps(dict(file=str(args.inp), frames=n, spike_frames=int(mask.any(1).sum()), spike_joint_frames=int(mask.sum()),
                          joints=sorted(int(j) for j in np.where(mask.any(0))[0]))))


if __name__ == '__main__':
    main()
