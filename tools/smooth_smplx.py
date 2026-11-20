"""Zero-phase low-pass filter for AMASS-style SMPL-X recordings (jitter removal).

usage (project venv): python tools/smooth_smplx.py in.npz out.npz --cutoff 8 [--stamps in_stamps.npy]

Rotations are filtered as quaternions, translation directly, on a uniform time grid, forward and backward (no lag).
Offline only; the real-time node uses a causal One Euro filter instead. Implementation: human_smplx_estimator/filters.py.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'human_smplx_estimator'))
from human_smplx_estimator.filters import lowpass_npz  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('npz'); p.add_argument('out')
    p.add_argument('--cutoff', type=float, required=True, help='cut-off frequency (Hz)')
    p.add_argument('--order', type=int, default=2, help='Butterworth order (applied forward and backward)')
    p.add_argument('--stamps', help='per-frame timestamps (s); default <npz stem>_stamps.npy, else uniform at mocap_frame_rate')
    a = p.parse_args()
    d = dict(np.load(a.npz))
    sp = a.stamps or os.path.splitext(a.npz)[0] + '_stamps.npy'
    stamps = np.load(sp) if os.path.exists(sp) else np.arange(len(d['poses'])) / float(d['mocap_frame_rate'])
    np.savez(a.out, **lowpass_npz(d, stamps, a.cutoff, a.order))
    print('saved', a.out)


if __name__ == '__main__':
    main()
