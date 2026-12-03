"""IdTracker of human_motion_refiner (the module imports FLK, which must be cloned as described in the README)."""
import os
import sys

import numpy as np
import pytest

FLK_DIR = os.path.join(os.path.dirname(__file__), '..', 'human_motion_refiner', 'FLK')
if not os.path.isdir(os.path.join(FLK_DIR, 'FLK')):
    pytest.skip('FLK not cloned', allow_module_level=True)
sys.path.insert(0, FLK_DIR)

from human_motion_refiner.human_motion_refiner import IdTracker, mean_joint_distance  # noqa: E402


_rng = np.random.default_rng(0)
TEMPLATE = np.column_stack([_rng.normal(0, 0.15, 17), _rng.normal(0, 0.5, 17), _rng.normal(0, 0.05, 17)])
TEMPLATE[:5] = np.nan   # head missing, as with SMPL-X input


def body(x, z=2.5):
    return TEMPLATE + [x, 0.0, z]


def test_ids_are_unique_ints_when_people_appear():
    t = IdTracker()
    assert t.update([body(-0.6)]) == [0]
    ids = t.update([body(-0.6), body(0.6)])
    assert ids == [0, 1] and all(type(i) is int for i in ids)
    assert t.update([body(0.6), body(-0.6), body(1.8)]) == [1, 0, 2]


def test_ids_follow_people_when_the_input_order_swaps():
    t = IdTracker()
    t.update([body(-0.6), body(0.6)])
    for k in range(10):
        a, b = body(-0.6 + 0.02 * k), body(0.6 - 0.02 * k)
        assert t.update([b, a] if k % 2 else [a, b]) == ([1, 0] if k % 2 else [0, 1])


def test_lost_id_is_recovered_then_forgotten():
    t = IdTracker(max_missed=5)
    t.update([body(-0.6), body(0.6)])
    for _ in range(5):
        assert t.update([body(-0.6)]) == [0]
    assert t.update([body(-0.6), body(0.6)]) == [0, 1]     # back within max_missed
    for _ in range(6):
        t.update([body(-0.6)])
    assert t.update([body(-0.6), body(0.6)]) == [0, 2]     # forgotten: new id


def test_far_jump_gets_a_new_id():
    t = IdTracker(max_dist=0.5)
    t.update([body(0.0)])
    assert t.update([body(1.5)]) == [1]


def test_mean_joint_distance_ignores_missing_joints():
    A, B = body(0.0), body(0.0) + [0.1, 0, 0]
    B[5] = np.nan
    assert mean_joint_distance(A, B) == pytest.approx(0.1)
    assert mean_joint_distance(A, np.full((17, 3), np.nan)) == np.inf
