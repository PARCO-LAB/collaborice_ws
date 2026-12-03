"""Batched SMPL-X forward + vertex normals on the GPU for all persons of a frame. Pure torch/numpy, no ROS/raylib.

Replaces SceneSMPL.update() (one CPU forward + numpy normals per person) with one forward for the whole batch;
the result is copied to the host in a single transfer and only the GL upload stays per person.
"""
import copy

import numpy as np
import smplx
import torch

NUM_BETAS = 16
PARAM_SIZES = {'betas': NUM_BETAS, 'global_orient': 3, 'body_pose': 63, 'left_hand_pose': 45,
               'right_hand_pose': 45, 'jaw_pose': 3}


def create_body_model(path):
    """CPU SMPL-X with the same options as human_smplx_estimator (full axis-angle hands, flat hand mean)."""
    return smplx.create(path, model_type='smplx', gender='neutral', use_pca=False, flat_hand_mean=True,
                        num_betas=NUM_BETAS).eval()


def vertex_normals(verts, faces):
    """(N, V, 3) vertices, (F, 3) long faces -> (N, V, 3) unit normals, same convention as SceneSMPL.compute_normals
    (area-weighted face normals summed per vertex, degenerate ones replaced by +Y)."""
    v0, v1, v2 = verts[:, faces[:, 0]], verts[:, faces[:, 1]], verts[:, faces[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    n = torch.zeros_like(verts)
    for k in range(3):
        n.index_add_(1, faces[:, k], fn)
    norm = n.norm(dim=-1, keepdim=True)
    up = torch.tensor([0.0, 1.0, 0.0], device=verts.device, dtype=verts.dtype)
    return torch.where(norm < 1e-5, up, n / norm.clamp_min(1e-5))


def pad_rows(rows, width):
    """List of 1-D sequences (possibly empty or shorter) -> (N, width) float32, zero padded / truncated."""
    out = np.zeros((len(rows), width), dtype=np.float32)
    for i, r in enumerate(rows):
        r = np.asarray(r, dtype=np.float32).reshape(-1)[:width]
        out[i, :len(r)] = r
    return out


class BatchedSmplx:
    def __init__(self, body_model, device='cuda'):
        self.device = torch.device(device)
        self.model = (body_model if self.device.type == 'cpu' else copy.deepcopy(body_model)).to(self.device)
        self.faces = torch.as_tensor(np.asarray(body_model.faces, dtype=np.int64), device=self.device)
        self.num_expression = int(body_model.num_expression_coeffs)
        w = body_model.J_regressor[0].detach().cpu().numpy()
        self.j0_template = w @ body_model.v_template.detach().cpu().numpy()
        self.j0_dirs = np.einsum('v,vck->ck', w, body_model.shapedirs.detach().cpu().numpy())

    def pelvis_rest(self, betas):
        """(N, 16) betas -> (N, 3) rest pelvis J0(betas): SMPL-X transl = pelvis - J0(betas)."""
        return self.j0_template + betas @ self.j0_dirs.T

    @torch.no_grad()
    def __call__(self, params):
        """params: name -> (N, k) array (PARAM_SIZES + 'transl'). Returns host (N, V, 3) verts and normals."""
        n = len(params['transl'])
        kw = {k: torch.as_tensor(params[k], dtype=torch.float32, device=self.device)
              for k in list(PARAM_SIZES) + ['transl']}
        zeros = lambda w: torch.zeros(n, w, device=self.device)  # noqa: E731
        # every input is passed explicitly: the module defaults have batch size 1
        out = self.model(**kw, leye_pose=zeros(3), reye_pose=zeros(3), expression=zeros(self.num_expression),
                         return_verts=True)
        verts = out.vertices
        both = torch.stack([verts, vertex_normals(verts, self.faces)]).cpu().numpy()
        return both[0], both[1]

    def warmup(self, n=2):
        self({**{k: np.zeros((n, w), np.float32) for k, w in PARAM_SIZES.items()},
              'transl': np.zeros((n, 3), np.float32)})
