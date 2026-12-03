"""Floor plane in the camera optical frame from an aligned RealSense depth image. Pure numpy, no ROS/raylib.

Plane convention: (n, d) with n a unit normal pointing up (towards the camera side) and n.p + d = height of p above the
floor, so d is the camera height. viewer_rotation(n) turns it into the optical -> Y-up rotation of the viewer.
"""
import numpy as np

OPTICAL_TO_YUP = np.diag([1.0, -1.0, -1.0])


def plane_from_camera(height, tilt_deg):
    """Floor from a camera height (m) and pitch (deg, > 0 looking down), camera without roll."""
    t = np.radians(tilt_deg)
    return np.array([0.0, -np.cos(t), -np.sin(t)]), float(height)


def viewer_rotation(n):
    """Optical frame -> Y-up viewer frame with the floor normal n on +Y: the smallest rotation after the axis flip, so
    for a camera without roll it equals Rx(-tilt) @ diag(1,-1,-1) (the camera_tilt_deg rotation)."""
    a = OPTICAL_TO_YUP @ (np.asarray(n, dtype=np.float64) / np.linalg.norm(n))
    b = np.array([0.0, 1.0, 0.0])
    v, c = np.cross(a, b), float(a @ b)
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0]) @ OPTICAL_TO_YUP
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (np.eye(3) + vx + vx @ vx / (1 + c)) @ OPTICAL_TO_YUP


def depth_points(depth, K, step=8, z_range=(0.3, 5.0)):
    """(H,W) depth in mm aligned to the colour image, K = (fx,fy,cx,cy) -> (N,3) points in metres on a pixel grid.
    Beyond about 5 m the RealSense floor noise exceeds 10 cm, so far points are dropped."""
    fx, fy, cx, cy = K
    sub = depth[::step, ::step].astype(np.float64) / 1000.0
    v, u = np.nonzero((sub > z_range[0]) & (sub < z_range[1]))
    z = sub[v, u]
    u, v = u * step, v * step
    return np.column_stack([(u - cx) * z / fx, (v - cy) * z / fy, z])


def refine_plane(points, n, d, c=0.08, iters=8):
    """Iteratively reweighted least squares (Tukey, scale c in m; extra weight 1/z^2 because stereo noise grows with z^2).
    Returns (n, d, fraction of points within c / 2) or None."""
    for _ in range(iters):
        r = points @ n + d
        w = np.where(np.abs(r) < c, (1 - (r / c) ** 2) ** 2, 0.0) / points[:, 2] ** 2
        if w.sum() <= 0:
            return None
        mu = (w[:, None] * points).sum(0) / w.sum()
        q = points - mu
        m = np.linalg.eigh((q * w[:, None]).T @ q)[1][:, 0]
        n = m if m @ n > 0 else -m
        d = float(-n @ mu)
    return n, d, float((np.abs(points @ n + d) < c / 2).mean())


def fit_floor(points, up, max_angle_deg=45.0, thresh=0.05, iters=256, min_frac=0.05, rng=None):
    """RANSAC among planes whose normal is within max_angle_deg of `up` (walls and people fail this test), then refine_plane.
    The plane with most inliers wins, unless another one with at least half its inliers lies more than 20 cm lower (the
    floor below a large table). Returns (n, d, inlier fraction) or None. The floor depth of a RealSense is noisy (MAD
    2-5 cm at 2-4 m), so a thin threshold would pick a random layer of the noise: the robust fit takes its middle."""
    if len(points) < 50:
        return None
    rng = np.random.default_rng(0) if rng is None else rng
    up = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    s = points[rng.integers(0, len(points), size=(iters, 3))]                 # (iters, 3 points, 3)
    n = np.cross(s[:, 1] - s[:, 0], s[:, 2] - s[:, 0])
    norm = np.linalg.norm(n, axis=1)
    ok = norm > 1e-9
    n, s = n[ok] / norm[ok, None], s[ok]
    n *= np.where(n @ up < 0, -1.0, 1.0)[:, None]
    ok = n @ up > np.cos(np.radians(max_angle_deg))
    n, s = n[ok], s[ok]
    if not len(n):
        return None
    d = -np.einsum('ij,ij->i', n, s[:, 0])
    count = (np.abs(points @ n.T + d) < thresh).sum(0)
    best = int(np.argmax(count))
    if count[best] < min_frac * len(points):
        return None
    lower = np.flatnonzero((count >= 0.5 * count[best]) & (d > d[best] + 0.2))
    k = lower[np.argmax(d[lower])] if len(lower) else best
    out = refine_plane(points, n[k], d[k])
    if out is None or out[0] @ up < np.cos(np.radians(max_angle_deg)):
        return None
    return out


class FloorEstimator:
    """Floor from successive depth images, smoothed (EMA `alpha`). A fit far from the current plane is ignored unless
    `max_rejects` in a row agree (the camera has moved); before the first fit the normal prior is `up` +-45 deg."""

    def __init__(self, up=(0.0, -1.0, 0.0), alpha=0.3, max_jump=0.1, max_jump_deg=5.0, max_rejects=3):
        self.up, self.alpha = np.asarray(up, dtype=np.float64), alpha
        self.max_jump, self.cos_jump, self.max_rejects = max_jump, np.cos(np.radians(max_jump_deg)), max_rejects
        self.plane, self.rejects = None, 0
        self.rng = np.random.default_rng(0)

    def update(self, depth, K):
        """Returns the current plane (n, d) or None."""
        points = depth_points(depth, K)
        fit = None if self.plane is None else fit_floor(points, self.plane[0], 15.0, rng=self.rng)
        if fit is None:                    # first fit, or the camera has turned: wide prior
            fit = fit_floor(points, self.up, 45.0, rng=self.rng)
        if fit is None:
            return self.plane
        n, d, _ = fit
        if self.plane is None:
            self.plane = (n, d)
        elif abs(d - self.plane[1]) < self.max_jump and n @ self.plane[0] > self.cos_jump:
            a = self.alpha
            m = (1 - a) * self.plane[0] + a * n
            self.plane = (m / np.linalg.norm(m), (1 - a) * self.plane[1] + a * d)
            self.rejects = 0
        else:
            self.rejects += 1
            if self.rejects >= self.max_rejects:
                self.plane, self.rejects = (n, d), 0
        return self.plane
