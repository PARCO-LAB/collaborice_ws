"""Camera-frame SMPL-X parameters <-> AMASS-style (Z-up) parameters. Pure numpy, no ROS."""
import numpy as np
from scipy.spatial.transform import Rotation

AMASS_NUM_BETAS = 16
SMPLX_NUM_SHAPE_COEFFS = 300  # betas come first in SMPLX_*.npz shapedirs, then expression

# camera frame (x right, y down, z forward) -> AMASS frame (Z up), a proper rotation.
R_CAM_TO_AMASS = np.array([[1.0, 0.0, 0.0],
                           [0.0, 0.0, 1.0],
                           [0.0, -1.0, 0.0]])


class PelvisRest:
    """Rest-pose pelvis joint J0(betas) of SMPL-X: pelvis position = J0(betas) + transl."""

    def __init__(self, model_path):
        data = np.load(model_path, allow_pickle=True)
        regressor = data['J_regressor']
        if regressor.dtype == object:
            regressor = regressor.item()
        weights = np.asarray(regressor[0].todense() if hasattr(regressor, 'todense')
                             else regressor[0]).reshape(-1)
        self.j0_template = weights @ data['v_template']
        self.j0_dirs = np.einsum('v,vck->ck', weights, data['shapedirs'][:, :, :SMPLX_NUM_SHAPE_COEFFS])

    def __call__(self, betas):
        betas = np.asarray(betas, dtype=np.float64)[:self.j0_dirs.shape[1]]
        return self.j0_template + self.j0_dirs[:, :len(betas)] @ betas


def cam_to_amass(global_orient_c, pelvis_c, betas, pelvis_rest, rot=R_CAM_TO_AMASS):
    """(N,3) axis-angle + (N,3) pelvis in the camera frame -> AMASS global_orient (N,3), trans (N,3)."""
    go = (Rotation.from_matrix(rot) * Rotation.from_rotvec(global_orient_c)).as_rotvec()
    return go, np.asarray(pelvis_c) @ rot.T - pelvis_rest(betas)


def amass_to_cam(global_orient_a, trans_a, betas, pelvis_rest, rot=R_CAM_TO_AMASS):
    go = (Rotation.from_matrix(rot.T) * Rotation.from_rotvec(global_orient_a)).as_rotvec()
    return go, (np.asarray(trans_a) + pelvis_rest(betas)) @ rot


def amass_dict(poses, trans, betas, fps, gender='neutral'):
    """Build the AMASS stageii-style dict (poses (N,165): root, body 63, jaw 3, eyes 6, hands 90)."""
    n = len(poses)
    b16 = np.zeros(AMASS_NUM_BETAS)
    b = np.asarray(betas)[:AMASS_NUM_BETAS]
    b16[:len(b)] = b
    poses = np.asarray(poses, dtype=np.float64)
    return dict(
        gender=np.array(gender), surface_model_type=np.array('smplx'),
        mocap_frame_rate=np.array(float(fps)), mocap_time_length=np.array(n / float(fps)),
        trans=np.asarray(trans, dtype=np.float64), poses=poses, betas=b16, num_betas=np.array(AMASS_NUM_BETAS),
        root_orient=poses[:, :3], pose_body=poses[:, 3:66], pose_hand=poses[:, 75:165],
        pose_jaw=poses[:, 66:69], pose_eye=poses[:, 69:75])


def assemble_poses(root, body, jaw, hands, eye=None):
    n = len(root)
    eye = np.zeros((n, 6)) if eye is None else eye
    return np.concatenate([root, body, jaw, eye, hands], axis=1)
