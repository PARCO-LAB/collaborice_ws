"""Batched helpers vs the per-person code of COMETH-viewer's SceneSMPL (no SMPL-X model or window needed)."""
import numpy as np
import torch

from smplx_viewer.batched_smplx import pad_rows, vertex_normals
from smplx_viewer.dynamic_viewer.SceneSMPL import compute_normals


def test_vertex_normals_match_scene_smpl():
    rng = np.random.default_rng(0)
    verts = rng.normal(size=(3, 50, 3)).astype(np.float32)
    faces = rng.integers(0, 50, size=(80, 3))
    faces[:5] = [10, 10, 11]                     # degenerate faces
    verts[:, 49] = verts[:, 48]                   # vertex without faces -> +Y
    faces = faces[(faces != 49).all(axis=1)]
    got = vertex_normals(torch.from_numpy(verts), torch.from_numpy(faces.astype(np.int64))).numpy()
    for i in range(len(verts)):
        np.testing.assert_allclose(got[i], compute_normals(verts[i], faces), atol=1e-5)
    np.testing.assert_allclose(got[:, 49], [[0.0, 1.0, 0.0]] * 3)


def test_pad_rows():
    out = pad_rows([[1, 2, 3], [], [4, 5, 6, 7, 8]], 4)
    np.testing.assert_array_equal(out, [[1, 2, 3, 0], [0, 0, 0, 0], [4, 5, 6, 7]])
    assert out.dtype == np.float32
