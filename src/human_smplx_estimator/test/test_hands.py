import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from human_smplx_estimator import hands as H
from human_smplx_estimator import arm_refine

K = (500.0, 500.0, 320.0, 240.0)


def hand(center=(320.0, 240.0), orient=None, pose=None):
    return {
        'orient': np.eye(3) if orient is None else orient,
        'pose': np.broadcast_to(np.eye(3), (15, 3, 3)).copy() if pose is None else pose,
        'center': np.asarray(center, dtype=float), 'size': 100.0, 'cam': np.zeros(3),
    }


def joints_for_boxes():
    j = np.zeros((127, 3), dtype=float)
    # Small, separate 3D clusters with distinct projected image centres.
    for ids, c in ((H.HAND_JOINTS['L'] + [20], (-0.45, 0.0, 2.0)),
                   (H.HAND_JOINTS['R'] + [21], (0.45, 0.0, 2.0))):
        for n, idx in enumerate(ids):
            j[idx] = np.asarray(c) + np.array([((n % 4) - 1.5) * .025,
                                                ((n // 4) - 2) * .02, 0.0])
    return j


def test_hand_boxes_square_margin_and_invalidity():
    j = joints_for_boxes()
    boxes, valid = H.hand_boxes(j, K, (480, 640, 3), margin=1.25, min_px=5)
    assert valid.tolist() == [True, True]
    for side, ids in enumerate((H.HAND_JOINTS['L'] + [20], H.HAND_JOINTS['R'] + [21])):
        b = boxes[side]
        assert b[2] - b[0] == pytest.approx(b[3] - b[1])
        pts = j[ids]
        uv = np.stack((K[0] * pts[:, 0] / pts[:, 2] + K[2],
                       K[1] * pts[:, 1] / pts[:, 2] + K[3]), axis=1)
        width = max(np.ptp(uv, axis=0)) * 1.25
        assert b[2] - b[0] >= width
        assert np.all(uv[:, 0] >= b[0]) and np.all(uv[:, 0] <= b[2])
        assert np.all(uv[:, 1] >= b[1]) and np.all(uv[:, 1] <= b[3])
    bad = j.copy()
    bad[H.HAND_JOINTS['L'][0], 2] = .1
    bad[H.HAND_JOINTS['R'] + [21], 0] += 10
    _, valid = H.hand_boxes(bad, K, (480, 640))
    assert valid.tolist() == [False, False]


def test_to_smplx_ray_orient_offset_and_fingers():
    h = hand()
    rw, f = H.to_smplx(h, 'R', K)
    np.testing.assert_allclose(rw, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(f, 0, atol=1e-10)
    dx = 80.0
    h = hand(center=(K[2] + dx, K[3]))
    rw, _ = H.to_smplx(h, 'R', K)
    angle = np.arctan(dx / K[0])
    expected_ray = Rotation.from_rotvec([0, angle, 0]).as_matrix()
    np.testing.assert_allclose(rw, expected_ray, atol=1e-8)
    h = hand(orient=Rotation.from_euler('z', 30, degrees=True).as_matrix())
    rw, _ = H.to_smplx(h, 'R', K)
    assert Rotation.from_matrix(rw).magnitude() == pytest.approx(np.deg2rad(30))
    off = Rotation.from_euler('xyz', [12, -7, 19], degrees=True).as_matrix()
    pose = np.broadcast_to(Rotation.from_euler('x', 10, degrees=True).as_matrix(), (15, 3, 3)).copy()
    h = hand(center=(390, 260), orient=Rotation.from_euler('y', 15, degrees=True).as_matrix(), pose=pose)
    rw, fv = H.to_smplx(h, 'R', K, off)
    ray = Rotation.from_rotvec([0, np.arctan(70 / K[0]), np.arctan(20 / K[1])]).as_matrix()
    # Exact general viewing ray via same documented z-to-ray construction.
    ray = arm_refine._rot_from_to(np.array([0., 0., 1.]), np.array([70 / K[0], 20 / K[1], 1.]), max_deg=90)
    np.testing.assert_allclose(rw, ray @ h['orient'] @ off.T, atol=1e-8)
    expected_f = off @ pose @ off.T
    np.testing.assert_allclose(fv, Rotation.from_matrix(expected_f).as_rotvec(), atol=1e-8)


def test_hand_update_apply_and_guard():
    rng = np.random.default_rng(44)
    body = rng.normal(0, .03, 63)
    go = np.array([.03, -.02, .01])
    hands = {'L': hand(center=(320, 240)), 'R': hand(center=(320, 240))}
    out = H.hand_update(go, body, hands, K)
    world = arm_refine.world_rotations(go, body)
    for s in 'LR':
        np.testing.assert_allclose(world[H.ELBOW[s]] @ Rotation.from_rotvec(out[s][0]).as_matrix(),
                                   H.to_smplx(hands[s], s, K)[0], atol=1e-8)
    guarded = H.hand_update(go, body, {'L': hand(orient=Rotation.from_euler('x', 150, degrees=True).as_matrix()),
                                      'R': hand()}, K, max_wrist_deg=20)
    assert guarded['L'] is None and guarded['R'] is not None
    assert H.hand_update(go, body, {'L': None, 'R': None}, K) == {'L': None, 'R': None}
    upd = {'L': (np.array([.2, .1, -.1]), np.arange(45.)), 'R': None}
    newbody, lf, rf = H.apply_update(body, upd)
    np.testing.assert_allclose(newbody[57:60], upd['L'][0])
    np.testing.assert_allclose(newbody[60:63], body[60:63])
    np.testing.assert_allclose(np.delete(newbody, np.s_[57:60]), np.delete(body, np.s_[57:60]))
    np.testing.assert_array_equal(lf, upd['L'][1]); assert rf is None
    applied = H.apply_hands(go, body, hands, K)
    expected = H.apply_update(body, H.hand_update(go, body, hands, K))
    np.testing.assert_allclose(applied[0], expected[0])
    np.testing.assert_allclose(applied[1], expected[1]); np.testing.assert_allclose(applied[2], expected[2])
    assert applied[3] == {'L': True, 'R': True}


def test_apply_hands_sequence_holds_nearest_valid_and_preserves_input():
    rng = np.random.default_rng(7)
    T = 30
    poses = rng.normal(0, .02, (T, 165))
    original = poses.copy()
    go = rng.normal(0, .01, (T, 3))
    data = [{'L': None, 'R': None} for _ in range(T)]
    # leading/trailing invalids; left valid at 5 and 20, right only at 12.
    for t in (5, 20):
        data[t]['L'] = (np.eye(3), np.full(45, t, dtype=float))
    data[12]['R'] = (np.eye(3), np.full(45, 12, dtype=float))
    # A wildly bent left wrist is rejected and must not become a hold source.
    data[15]['L'] = (Rotation.from_euler('x', 170, degrees=True).as_matrix(), np.full(45, 999.))
    result = H.apply_hands_sequence(poses, go, data, max_wrist_deg=110)
    np.testing.assert_array_equal(poses, original)
    for t in range(T):
        nearest_l = 5 if abs(t - 5) <= abs(t - 20) else 20
        np.testing.assert_array_equal(result[t, 75:120], np.full(45, nearest_l, dtype=float))
        np.testing.assert_array_equal(result[t, 120:165], np.full(45, 12, dtype=float))
    t = 5
    world = arm_refine.world_rotations(go[t], result[t, 3:66])
    local = Rotation.from_rotvec(result[t, 3 + (H.WRIST['L'] - 1) * 3:3 + H.WRIST['L'] * 3]).as_matrix()
    np.testing.assert_allclose(world[H.ELBOW['L']] @ local, np.eye(3), atol=1e-8)


def test_sequence_side_never_valid_keeps_input():
    poses = np.zeros((4, 165))
    poses[:, 120:165] = 3.0
    out = H.apply_hands_sequence(poses, np.zeros((4, 3)), [{'L': None, 'R': None} for _ in range(4)])
    np.testing.assert_array_equal(out[:, 120:165], poses[:, 120:165])
    np.testing.assert_array_equal(out[:, 75:120], poses[:, 75:120])


def test_assign_landmarks_nearest_wrist_one_detection_each():
    K = (600.0, 600.0, 424.0, 240.0)
    j = np.zeros((127, 3)); j[:, 2] = 2.0
    j[H.WRIST['L']] = [0.3, 0.0, 2.0]; j[H.WRIST['R']] = [-0.3, 0.0, 2.0]           # image x = 424 + 600*(+-0.3)/2
    uvL, uvR = np.array([514.0, 240.0]), np.array([334.0, 240.0])
    def det(uv):
        d = np.zeros((21, 3), np.float32); d[:, :2] = uv + np.arange(21)[:, None] * 0.5; d[0, :2] = uv; return d
    far = det(np.array([100.0, 400.0]))
    out = H.assign_landmarks([det(uvR), far, det(uvL)], [j], K)
    assert out.shape == (1, 2, 21, 3)
    assert np.allclose(out[0, 0, 0, :2], uvL) and np.allclose(out[0, 1, 0, :2], uvR)       # [left, right]
    out2 = H.assign_landmarks([far], [j], K)
    assert np.isnan(out2).all()                                                              # farther than max_px: unassigned
    out3 = H.assign_landmarks([det(uvL)], [j], K)
    assert np.isfinite(out3[0, 0]).all() and np.isnan(out3[0, 1]).all()
