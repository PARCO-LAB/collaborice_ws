from pyray import (
    Vector2, Vector3, Vector4, Transform, Matrix, Camera3D,
    Color, Rectangle, Model, Mesh, Texture, RenderTexture)
from raylib import *
import os
import torch
import numpy as np
import smplx

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SMPL_ROOT = os.path.join(MODULE_DIR, "models")
DEFAULT_SMPL_FILE = os.path.join(DEFAULT_SMPL_ROOT, "smpl", "SMPL_NEUTRAL.pkl")
DEFAULT_SMPLX_FILE = os.path.join(DEFAULT_SMPL_ROOT, "smpl", "SMPLX_NEUTRAL.npz")
MODEL_BODY_POSE_SIZE = {
    "smpl": 69,
    "smplx": 63,
}
MODEL_BETA_SIZE = {
    "smpl": 10,
    "smplx": 16,
}

def compute_normals(verts, faces):
    normals = np.zeros(verts.shape, dtype=np.float32)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    face_normals = np.cross(v1 - v0, v2 - v0)

    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)

    bad_normals = (norms < 1e-5).flatten()
    normals[bad_normals] = [0.0, 1.0, 0.0]
    norms[bad_normals] = 1.0

    return (normals / norms).astype(np.float32)

def _tensor_param(values, width):
    if values is None:
        values = torch.zeros(width, dtype=torch.float32)
    values = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    result = torch.zeros(width, dtype=torch.float32)
    count = min(width, values.numel())
    if count:
        result[:count] = values[:count]
    return result.reshape(1, width)


def _model_type_from_path(model_path):
    if not isinstance(model_path, str):
        return "smpl"
    name = os.path.basename(model_path).lower()
    if "smplx" in name or "smpl-x" in name:
        return "smplx"
    return "smpl"


def _model_ext_from_path(model_path, fallback="pkl"):
    if not isinstance(model_path, str):
        return fallback
    ext = os.path.splitext(model_path)[1].lstrip(".").lower()
    return ext or fallback


def _model_forward_kwargs(
    model_type,
    betas,
    body_pose,
    global_orient,
    transl=None,
    left_hand_pose=None,
    right_hand_pose=None,
    jaw_pose=None,
    leye_pose=None,
    reye_pose=None,
):
    kwargs = {
        "betas": _tensor_param(betas, MODEL_BETA_SIZE.get(model_type, 10)),
        "body_pose": _tensor_param(
            body_pose,
            MODEL_BODY_POSE_SIZE.get(model_type, 69),
        ),
        "global_orient": _tensor_param(global_orient, 3),
    }
    if transl is not None:
        kwargs["transl"] = _tensor_param(transl, 3)

    if model_type == "smplx":
        kwargs.update(
            {
                "left_hand_pose": _tensor_param(left_hand_pose, 45),
                "right_hand_pose": _tensor_param(right_hand_pose, 45),
                "jaw_pose": _tensor_param(jaw_pose, 3),
                "leye_pose": _tensor_param(leye_pose, 3),
                "reye_pose": _tensor_param(reye_pose, 3),
            }
        )
    return kwargs


def CreateDynamicMesh(smpl_model, model_type="smpl"):
    with torch.no_grad():
        init_output = smpl_model(
            **_model_forward_kwargs(
                model_type,
                betas=torch.zeros(MODEL_BETA_SIZE.get(model_type, 10)),
                body_pose=torch.zeros(MODEL_BODY_POSE_SIZE.get(model_type, 69)),
                global_orient=torch.zeros(3),
            )
        )
    verts = init_output.vertices.detach().cpu().numpy().squeeze().astype(np.float32)
    faces_ccw = smpl_model.faces.astype(np.uint16)
    normals = compute_normals(verts, faces_ccw)

    uvs = np.zeros((verts.shape[0], 2), dtype=np.float32)
    center_x = np.mean(verts[:, 0])
    center_z = np.mean(verts[:, 2])
    min_y = np.min(verts[:, 1])
    max_y = np.max(verts[:, 1])
    range_y = max_y - min_y if (max_y - min_y) > 0.0 else 1.0

    uvs[:, 0] = (np.arctan2(verts[:, 2] - center_z, verts[:, 0] - center_x) / (2.0 * np.pi)) + 0.5
    uvs[:, 1] = (verts[:, 1] - min_y) / range_y

    colors = np.full((verts.shape[0], 4), 255, dtype=np.uint8)

    mesh = Mesh()
    mesh.vertexCount = verts.shape[0]
    mesh.triangleCount = faces_ccw.shape[0]

    mesh.vertices = MemAlloc(verts.nbytes)
    mesh.normals = MemAlloc(normals.nbytes)
    mesh.texcoords = MemAlloc(uvs.nbytes)
    mesh.colors = MemAlloc(colors.nbytes)
    mesh.indices = MemAlloc(faces_ccw.nbytes)

    ffi.memmove(mesh.vertices, ffi.cast("void *", verts.flatten().ctypes.data), verts.nbytes)
    ffi.memmove(mesh.normals, ffi.cast("void *", normals.flatten().ctypes.data), normals.nbytes)
    ffi.memmove(mesh.texcoords, ffi.cast("void *", uvs.flatten().ctypes.data), uvs.nbytes)
    ffi.memmove(mesh.colors, ffi.cast("void *", colors.flatten().ctypes.data), colors.nbytes)
    ffi.memmove(mesh.indices, ffi.cast("void *", faces_ccw.flatten().ctypes.data), faces_ccw.nbytes)

    UploadMesh(ffi.addressof(mesh), True)
    return mesh, faces_ccw


def _resolve_model_path(model_path, model_type=None):
    if model_path is None:
        if model_type == "smplx":
            return DEFAULT_SMPLX_FILE, "npz", "smplx"
        return DEFAULT_SMPL_FILE, "pkl", "smpl"

    if not isinstance(model_path, str):
        return model_path, None, model_type or "smpl"

    candidate = model_path
    if not os.path.isabs(candidate):
        package_relative = os.path.join(MODULE_DIR, candidate)
        if os.path.exists(package_relative):
            candidate = package_relative
    candidate = os.path.abspath(candidate)

    if os.path.isfile(candidate):
        inferred_type = model_type or _model_type_from_path(candidate)
        return candidate, _model_ext_from_path(candidate), inferred_type

    if os.path.isdir(candidate):
        inferred_type = model_type or _model_type_from_path(candidate)
        return candidate, "npz" if inferred_type == "smplx" else "pkl", inferred_type

    inferred_type = model_type or _model_type_from_path(candidate)
    return candidate, "npz" if inferred_type == "smplx" else "pkl", inferred_type


class SceneSMPL:
    def __init__(
        self,
        basic_shader,
        color=BLUE,
        smpl_model=None,
        model_type=None,
        gender="neutral",
        auto_floor=True,
    ):
        # Tensori indipendenti per istanza
        model_path, model_ext, resolved_model_type = _resolve_model_path(smpl_model, model_type)
        self.model_type = resolved_model_type
        self.betas = torch.zeros(MODEL_BETA_SIZE.get(self.model_type, 10))
        self.pose = torch.zeros(MODEL_BODY_POSE_SIZE.get(self.model_type, 69))
        self.orient = torch.zeros(3)
        self.transl = torch.zeros(3)
        self.left_hand_pose = torch.zeros(45)
        self.right_hand_pose = torch.zeros(45)
        self.jaw_pose = torch.zeros(3)
        self.leye_pose = torch.zeros(3)
        self.reye_pose = torch.zeros(3)

        # Mesh base
        if isinstance(smpl_model, str) or smpl_model is None:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"{self.model_type.upper()} model not found: {model_path}")
            create_kwargs = {
                "model_type": self.model_type,
                "gender": gender,
                "ext": model_ext,
            }
            if self.model_type == "smplx":
                create_kwargs.update(
                    {
                        "use_pca": False,
                        "num_betas": MODEL_BETA_SIZE["smplx"],
                    }
                )
            smpl_model = smplx.create(
                model_path,
                **create_kwargs,
            )
        self.smpl_model = smpl_model
        if hasattr(self.smpl_model, "eval"):
            self.smpl_model.eval()
        self.mesh, self.faces = CreateDynamicMesh(self.smpl_model, self.model_type)
        self.model = LoadModelFromMesh(self.mesh)
        self.forward_shader = self.model.materials[0].shader
        self.model.materials[0].shader = basic_shader
        self.model.materials[0].maps[0].color = WHITE
        self.color = color

        self.position = Vector3Zero()
        self.hip_pos = Vector3Zero()
        self.lowest_y = 0.0
        self.raw_joints = None
        self.bbox_min = np.zeros(3, dtype=np.float32)
        self.bbox_max = np.zeros(3, dtype=np.float32)
        self.auto_floor = auto_floor

    def is_transparent(self):
        return self.color.a < 255

    def update(
        self,
        pose=None,
        betas=None,
        orient=None,
        transl=None,
        left_hand_pose=None,
        right_hand_pose=None,
        pose_hand=None,
        jaw_pose=None,
        leye_pose=None,
        reye_pose=None,
        eye_pose=None,
    ):
        if pose is not None:    self.pose = pose
        if betas is not None:   self.betas = betas
        if orient is not None:  self.orient = orient
        if transl is not None:  self.transl = transl
        if pose_hand is not None:
            pose_hand = np.asarray(pose_hand, dtype=np.float32).reshape(-1)
            left_hand_pose = pose_hand[:45]
            right_hand_pose = pose_hand[45:90]
        if eye_pose is not None:
            eye_pose = np.asarray(eye_pose, dtype=np.float32).reshape(-1)
            leye_pose = eye_pose[:3]
            reye_pose = eye_pose[3:6]
        if left_hand_pose is not None: self.left_hand_pose = left_hand_pose
        if right_hand_pose is not None: self.right_hand_pose = right_hand_pose
        if jaw_pose is not None: self.jaw_pose = jaw_pose
        if leye_pose is not None: self.leye_pose = leye_pose
        if reye_pose is not None: self.reye_pose = reye_pose

        with torch.no_grad():
            smpl_output = self.smpl_model(
                **_model_forward_kwargs(
                    self.model_type,
                    betas=self.betas,
                    body_pose=self.pose,
                    global_orient=self.orient,
                    transl=self.transl,
                    left_hand_pose=self.left_hand_pose,
                    right_hand_pose=self.right_hand_pose,
                    jaw_pose=self.jaw_pose,
                    leye_pose=self.leye_pose,
                    reye_pose=self.reye_pose,
                )
            )
        all_verts = smpl_output.vertices.detach().cpu().numpy().astype(np.float32).squeeze()
        all_joints = smpl_output.joints.detach().cpu().numpy().squeeze()
        self.update_geometry(all_verts, all_joints)


    def update_geometry(self, verts, joints):
        self.raw_joints = joints
        normals = compute_normals(verts, self.faces)

        v_data = np.ascontiguousarray(verts, dtype=np.float32)
        n_data = np.ascontiguousarray(normals, dtype=np.float32)
        self.lowest_y = float(np.min(v_data[:, 1]))
        if self.auto_floor:
            self.position = Vector3(0.0, -self.lowest_y, 0.0)
        else:
            self.position = Vector3Zero()
        position_np = np.asarray([self.position.x, self.position.y, self.position.z], dtype=np.float32)
        self.bbox_min = np.min(v_data, axis=0) + position_np
        self.bbox_max = np.max(v_data, axis=0) + position_np
        self.hip_pos = Vector3(float(joints[0, 0]), float(joints[0, 1]), float(joints[0, 2]))

        UpdateMeshBuffer(self.model.meshes[0], 0, ffi.cast("void *", v_data.ctypes.data), v_data.nbytes, 0)
        UpdateMeshBuffer(self.model.meshes[0], 2, ffi.cast("void *", n_data.ctypes.data), n_data.nbytes, 0)

    def draw_shadow(self, shader):
        self.model.materials[0].shader = shader
        DrawModel(self.model, self.position, 1.0, WHITE)


    def draw_gbuffer(self, shader):
        self.model.materials[0].shader = shader
        DrawModel(self.model, self.position, 1.0, self.color)

    def draw_forward(self):
        self.model.materials[0].shader = self.forward_shader
        DrawModel(self.model, self.position, 1.0, self.color)

    def unload(self):
        UnloadModel(self.model)
