"""Floor fit on synthetic depth images and the optical -> viewer rotation (no ROS, no window)."""
import numpy as np
from scipy.spatial.transform import Rotation

from smplx_viewer.floor import FloorEstimator, fit_floor, depth_points, plane_from_camera, viewer_rotation

K = (600.0, 600.0, 424.0, 240.0)


def render(planes, noise=0.0, seed=0, size=(480, 848)):
    """Depth image (mm) of the nearest of several (n, d) planes (n.p + d = 0, camera at the origin)."""
    h, w = size
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    ray = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones_like(u)], -1)
    z = np.full((h, w), np.inf)
    for n, d, mask in planes:
        t = -d / (ray @ n)
        t[(t <= 0) | ~mask(u, v)] = np.inf
        z = np.minimum(z, t)
    z += np.random.default_rng(seed).normal(0, noise, z.shape) * z ** 2      # stereo-like noise
    return np.where(np.isfinite(z) & (z < 8), z * 1000, 0).astype(np.uint16)


def everywhere(u, v):
    return np.ones_like(u, bool)


def test_viewer_rotation_matches_the_tilt_rotation():
    for tilt in (0.0, 15.0, 24.0, 40.0):
        n, _ = plane_from_camera(1.5, tilt)
        expected = Rotation.from_euler('x', -tilt, degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        np.testing.assert_allclose(viewer_rotation(n), expected, atol=1e-12)
    n = Rotation.from_euler('z', 7, degrees=True).apply(plane_from_camera(1.5, 20)[0])   # with roll
    R = viewer_rotation(n)
    np.testing.assert_allclose(R @ n, [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)


def test_floor_from_noisy_depth_ignores_walls_and_tables():
    n, d = plane_from_camera(1.62, 24.0)
    n = Rotation.from_euler('z', 3, degrees=True).apply(n)
    wall = (np.array([0.0, 0.0, -1.0]), 5.0, lambda u, v: v < 200)                  # back wall
    table = (n, d - 0.75, lambda u, v: (u > 500) & (u < 800) & (v > 260))         # large table top, 75 cm high
    depth = render([(n, d, everywhere), wall, table], noise=0.004)
    got_n, got_d, frac = fit_floor(depth_points(depth, K), [0, -1, 0])
    assert np.degrees(np.arccos(got_n @ n)) < 1.0
    assert abs(got_d - d) < 0.02 and frac > 0.2


def test_estimator_smooths_and_follows_a_moved_camera():
    n, d = plane_from_camera(1.6, 20.0)
    est = FloorEstimator()
    for k in range(3):
        plane = est.update(render([(n, d, everywhere)], noise=0.004, seed=k), K)
    assert abs(plane[1] - d) < 0.02
    n2, d2 = plane_from_camera(1.2, 35.0)                                         # camera moved: accepted after 3 fits
    planes = [est.update(render([(n2, d2, everywhere)], noise=0.004, seed=10 + k), K) for k in range(3)]
    assert abs(planes[0][1] - d) < 0.02 and abs(planes[-1][1] - d2) < 0.02
    assert est.update(np.zeros((480, 848), np.uint16), K) is planes[-1]           # no depth: keep the plane
