#!/usr/bin/env python3
"""Redo the whole-sequence refinement of a smplx_offline run from its <name>_records.pkl (no inference, no ROS node).

usage (ROS env, install/ and project venv sourced):
    python tools/refine_from_records.py data/batch/records/h1t1_records.pkl --out data/refined/h1t1.npz [--no-recenter] [--no-merge] [--main-only]
Runs SmplxOffline.save_track on the main track (fragments of the same subject merged unless --no-merge), with the node's default
parameters; any smplx_offline parameter can be overridden with --set name=value (e.g. --set w_shoulder=0.8).
"""
import argparse
import logging
import os
import pickle
from types import SimpleNamespace

import numpy as np

from human_smplx_estimator import arm_refine as ar
from human_smplx_estimator.amass import PelvisRest
from human_smplx_estimator.smplx_offline import SmplxOffline, merge_tracks
from human_smplx_estimator.utils import find_multihmr

DEFAULTS = dict(use_depth=True, save_raw=True, hold_on_miss=True, min_track_frames=30, median_window=9, w_shoulder=ar.DEFAULT_W[0],
                w_elbow=ar.DEFAULT_W[1], w_wrist=ar.DEFAULT_W[2], ik_iters=300, lowpass_hz=8.0, fps=0.0, use_hands=True,
                wrist_max_deg=110.0, hands_refine=True, hands_fit_sigma_f=0.25, depth_recenter=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('records')
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-recenter', action='store_true')
    ap.add_argument('--no-merge', action='store_true')
    ap.add_argument('--set', nargs='*', default=[], metavar='name=value')
    args = ap.parse_args()
    p = dict(DEFAULTS)
    for kv in args.set:
        k, v = kv.split('=')
        p[k] = type(DEFAULTS[k])(float(v) if isinstance(DEFAULTS[k], (int, float)) and not isinstance(DEFAULTS[k], bool) else v == 'True')
    p['depth_recenter'] = p['depth_recenter'] and not args.no_recenter
    with open(args.records, 'rb') as f:
        rec = pickle.load(f)
    log = logging.getLogger('refine')
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    models = find_multihmr() + '/models'
    node = SimpleNamespace(p=p, models_dir=models, pelvis_rest=PelvisRest(f'{models}/smplx/SMPLX_NEUTRAL.npz'), K=rec['K'], hands=True,
                           mp=True if p['hands_refine'] else None, get_logger=lambda: SimpleNamespace(info=log.info, warn=log.warning, error=log.error))
    tracks = {t: f for t, f in rec['data'].items() if len(f) >= p['min_track_frames']}
    main_id = max(tracks, key=lambda t: len(tracks[t]))
    frames, merged = (tracks[main_id], []) if args.no_merge else merge_tracks(tracks, main_id)
    log.info(f'tracks {({t: len(f) for t, f in tracks.items()})}; main {main_id}, merged {merged} -> {len(frames)} frames')
    SmplxOffline.save_track(node, main_id, frames, np.asarray(rec['stamps']), args.out)


if __name__ == '__main__':
    main()
