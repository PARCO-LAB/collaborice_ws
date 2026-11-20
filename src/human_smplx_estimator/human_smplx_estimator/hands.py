"""Finger/wrist estimation with WiLoR (MANO) and its conversion to SMPL-X. No ROS imports.

WiLoR regresses a right-hand MANO model from a 256x192 crop (left hands are mirrored). SMPL-X hands are MANO, so the 15 finger
rotations map one to one, but three things must be handled (see `to_smplx`):
  * crop camera -> full camera: the global orientation is defined in a virtual camera looking at the crop centre, so it is
    rotated by the rotation that brings the optical axis onto the viewing ray of the crop centre;
  * left hands: mirrored crop in, mirrored (x -> -x) rotations out;
  * frame offset: wrist world rotation = R_mano R_off^T and finger rotations R_off R R_off^T, with R_off the rotation between the
    rest frames of MANO and SMPL-X hands. Fitting the 16 rest joints of both models gives a rotation below 4 degrees (the residual is
    hand shape, not frame), and the finger direction is the same (-x for the right hand), so R_off is the identity.
The wrist (a body joint of SMPL-X) is finally expressed relative to the forearm: local = forearm_world^T R_wrist_world.
"""
import os
import sys
from contextlib import contextmanager

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .arm_refine import _rot_from_to, world_rotations
from .utils import find_wilor

MIRROR = np.diag([-1.0, 1.0, 1.0])
# SMPL-X joint indices (in the 127-joint output): hand joints and wrists
HAND_JOINTS = {'L': list(range(25, 40)), 'R': list(range(40, 55))}
WRIST = {'L': 20, 'R': 21}
ELBOW = {'L': 18, 'R': 19}
# rest-frame offsets MANO (right, or mirrored for left) -> SMPL-X: identity within 4 degrees (see the module docstring)
R_OFF = {'R': np.eye(3), 'L': np.eye(3)}


@contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class WiLoRHands:
    def __init__(self, wilor_path=None, device='cuda', fp16=False, rescale=2.0, log=print):
        path = wilor_path or find_wilor()
        ckpt = os.path.join(path, 'pretrained_models', 'wilor_final.ckpt')
        if not os.path.isfile(ckpt):
            raise RuntimeError(f'{ckpt} not found: clone https://github.com/rolpotamias/WiLoR there and download wilor_final.ckpt (see README)')
        if not os.path.isfile(os.path.join(path, 'mano_data', 'MANO_RIGHT.pkl')):
            raise RuntimeError(f'{path}/mano_data/MANO_RIGHT.pkl not found: download MANO from https://mano.is.tue.mpg.de (licence required)')
        if path not in sys.path:
            sys.path.insert(0, path)
        from wilor.models import load_wilor
        from wilor.datasets.utils import expand_to_aspect_ratio, generate_image_patch_cv2
        self._expand, self._patch = expand_to_aspect_ratio, generate_image_patch_cv2
        with _cwd(path):  # WiLoR resolves ./mano_data and the config relative to the cwd
            self.model, self.cfg = load_wilor(checkpoint_path='./pretrained_models/wilor_final.ckpt',
                                              cfg_path='./pretrained_models/model_config.yaml')
        self.device = torch.device(device)
        self.model = self.model.to(self.device).eval()
        self.fp16 = fp16
        if fp16:
            self.model = self.model.half()
        self.rescale = rescale
        self.img_size = self.cfg.MODEL.IMAGE_SIZE
        self.mean = 255.0 * np.array(self.cfg.MODEL.IMAGE_MEAN)
        self.std = 255.0 * np.array(self.cfg.MODEL.IMAGE_STD)
        self.bbox_shape = self.cfg.MODEL.get('BBOX_SHAPE', None)
        self.log = log

    def _crop(self, bgr, box, right):
        center = (box[:2] + box[2:]) / 2.0
        size = self._expand(self.rescale * (box[2:] - box[:2]), target_aspect_ratio=self.bbox_shape).max()
        patch, _ = self._patch(bgr, center[0], center[1], size, size, self.img_size, self.img_size, not right, 1.0, 0,
                               border_mode=cv2.BORDER_CONSTANT)
        patch = patch[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)             # RGB, CHW
        patch = (patch - self.mean[:, None, None]) / self.std[:, None, None]
        return patch, center, size

    @torch.no_grad()
    def infer(self, bgr, boxes, right):
        """boxes (n,4) xyxy pixels, right (n,) bool. Returns per hand dict: orient (3,3) global rotation in the crop camera
        (already un-mirrored for left hands), pose (15,3,3) finger rotations (un-mirrored), center (2,), size, cam (3,)."""
        if len(boxes) == 0:
            return []
        crops = [self._crop(bgr, np.asarray(b, dtype=np.float32), bool(r)) for b, r in zip(boxes, right)]
        x = torch.from_numpy(np.stack([c[0] for c in crops])).to(self.device)
        x = x.half() if self.fp16 else x.float()
        out = self.model({'img': x})
        orient = out['pred_mano_params']['global_orient'].float().reshape(len(crops), 3, 3).cpu().numpy()
        pose = out['pred_mano_params']['hand_pose'].float().reshape(len(crops), 15, 3, 3).cpu().numpy()
        cam = out['pred_cam'].float().cpu().numpy()
        res = []
        for i, (c, r) in enumerate(zip(crops, right)):
            o, p = orient[i].astype(np.float64), pose[i].astype(np.float64)
            if not r:                                   # undo the mirroring applied to the crop
                o, p = MIRROR @ o @ MIRROR, MIRROR @ p @ MIRROR
            res.append(dict(orient=o, pose=p, center=c[1], size=float(c[2]), cam=cam[i]))
        return res


def hand_boxes(joints_cam, K, image_shape, margin=1.25, min_px=40):
    """Boxes (2,4) [left, right] around the projected SMPL-X hand joints + wrist, and a validity flag per hand."""
    fx, fy, cx, cy = K
    h, w = image_shape[:2]
    boxes, ok = np.zeros((2, 4), dtype=np.float32), np.zeros(2, dtype=bool)
    for k, side in enumerate('LR'):
        pts = joints_cam[HAND_JOINTS[side] + [WRIST[side]]]
        if np.any(pts[:, 2] <= 0.1):
            continue
        uv = np.stack([fx * pts[:, 0] / pts[:, 2] + cx, fy * pts[:, 1] / pts[:, 2] + cy], 1)
        c = (uv.min(0) + uv.max(0)) / 2.0
        s = max(np.ptp(uv, axis=0).max() * margin, min_px)
        boxes[k] = [c[0] - s / 2, c[1] - s / 2, c[0] + s / 2, c[1] + s / 2]
        ok[k] = (c[0] > 0) and (c[0] < w) and (c[1] > 0) and (c[1] < h)
    return boxes, ok


def to_smplx(hand, side, K, r_off=None):
    """WiLoR output of one hand -> (wrist world rotation (3,3) in the camera frame, finger rotvecs (15,3) in SMPL-X convention)."""
    r_off = R_OFF[side] if r_off is None else r_off
    fx, fy, cx, cy = K
    ray = np.array([(hand['center'][0] - cx) / fx, (hand['center'][1] - cy) / fy, 1.0])
    r_ray = _rot_from_to(np.array([0.0, 0.0, 1.0]), ray, max_deg=90.0)
    r_w = r_ray @ hand['orient'] @ r_off.T
    fingers = r_off @ hand['pose'] @ r_off.T
    return r_w, Rotation.from_matrix(fingers).as_rotvec()


def hand_update(global_orient, body_pose, hands, K, max_wrist_deg=110.0, r_off=None):
    """Wrist (relative to the forearm of `body_pose`) and fingers from WiLoR outputs.
    hands: {'L': hand or None, 'R': hand or None}. Returns {'L': (wrist_rotvec (3,), fingers (45,)) or None, 'R': ...};
    a side is None when absent or when the wrist would bend more than `max_wrist_deg` from the forearm (implausible)."""
    world = world_rotations(global_orient, np.asarray(body_pose, dtype=np.float64).reshape(-1))
    out = {'L': None, 'R': None}
    for side in 'LR':
        hand = hands.get(side)
        if hand is None:
            continue
        r_w, f = to_smplx(hand, side, K, None if r_off is None else r_off[side])
        local = Rotation.from_matrix(world[ELBOW[side]].T @ r_w).as_rotvec()
        if np.degrees(np.linalg.norm(local)) <= max_wrist_deg:
            out[side] = (local, f.reshape(-1))
    return out


def apply_update(body_pose, update):
    """Write the wrists of a hand_update into a body pose (63,). Returns (body_pose, left_fingers or None, right_fingers or None)."""
    body = np.asarray(body_pose, dtype=np.float64).reshape(21, 3).copy()
    fingers = {'L': None, 'R': None}
    for side in 'LR':
        if update.get(side) is not None:
            body[WRIST[side] - 1] = update[side][0]
            fingers[side] = update[side][1]
    return body.reshape(-1), fingers['L'], fingers['R']


def apply_hands(global_orient, body_pose, hands, K, max_wrist_deg=110.0, r_off=None):
    """hand_update + apply_update in one call. Returns (body_pose (63,), left (45,) or None, right (45,) or None, used {'L','R'})."""
    upd = hand_update(global_orient, body_pose, hands, K, max_wrist_deg, r_off)
    body, lf, rf = apply_update(body_pose, upd)
    return body, lf, rf, {s: upd[s] is not None for s in 'LR'}


def apply_hands_sequence(poses, global_orient_cam, hand_data, max_wrist_deg=110.0):
    """Offline: set wrists and fingers of a whole sequence.
    poses (T,165) AMASS-layout poses whose body_pose is final (after the arm refinement); global_orient_cam (T,3) root rotation in
    the camera frame (needed for the kinematic chain); hand_data: list (T,) of {'L': (R_wrist_world (3,3), fingers (45,)) or None, 'R': ...}.
    Frames without a valid hand estimate hold the nearest valid one; sides never valid keep the Multi-HMR values."""
    out = np.array(poses, dtype=np.float64)
    n = len(out)
    for side in 'LR':
        idx_w = 3 + (WRIST[side] - 1) * 3
        sl = slice(75, 120) if side == 'L' else slice(120, 165)
        valid = np.zeros(n, bool)
        wrist = np.zeros((n, 3))
        fing = np.zeros((n, 45))
        for t in range(n):
            d = hand_data[t].get(side)
            if d is None:
                continue
            world = world_rotations(global_orient_cam[t], out[t, 3:66])
            local = Rotation.from_matrix(world[ELBOW[side]].T @ d[0]).as_rotvec()
            if np.degrees(np.linalg.norm(local)) <= max_wrist_deg:
                valid[t], wrist[t], fing[t] = True, local, d[1]
        if not valid.any():
            continue
        vi = np.nonzero(valid)[0]
        nearest = vi[np.abs(np.arange(n)[:, None] - vi[None]).argmin(1)]      # hold the nearest valid frame
        out[:, idx_w:idx_w + 3] = wrist[nearest]
        out[:, sl] = fing[nearest]
    return out


class MediaPipeHands:
    """MediaPipe Hand Landmarker (Tasks API, IMAGE mode, CPU) with assignment of the detections to the SMPL-X wrists."""

    def __init__(self, model_path=None, min_conf=0.3):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        path = model_path or os.path.join(find_wilor(), 'pretrained_models', 'hand_landmarker.task')
        if not os.path.isfile(path):
            raise RuntimeError(f'{path} not found: download hand_landmarker.task (see README)')
        self._mp = mp
        opts = vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=path),
                                            running_mode=vision.RunningMode.IMAGE, num_hands=4,
                                            min_hand_detection_confidence=min_conf)
        self.detector = vision.HandLandmarker.create_from_options(opts)

    def detect(self, bgr):
        """List of (21,3) landmarks (x, y in pixels, z relative) for all hands in the image."""
        h, w = bgr.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[:, :, ::-1]))
        res = self.detector.detect(img)
        return [np.array([[p.x * w, p.y * h, p.z] for p in pts], dtype=np.float32) for pts in res.hand_landmarks]


def assign_landmarks(detections, persons_joints, K, max_px=80.0):
    """Give each detected hand to the nearest projected SMPL-X wrist (one detection per wrist). persons_joints: list of (127,3)
    camera-frame joints. Returns an array (n_persons, 2, 21, 3) [left, right], NaN where no hand was assigned."""
    fx, fy, cx, cy = K
    out = np.full((len(persons_joints), 2, 21, 3), np.nan, dtype=np.float32)
    cands = []
    for pi, j in enumerate(persons_joints):
        for k, side in enumerate('LR'):
            w = j[WRIST[side]]
            if w[2] <= 0.1:
                continue
            uv = np.array([fx * w[0] / w[2] + cx, fy * w[1] / w[2] + cy])
            for di, det in enumerate(detections):
                d = float(np.linalg.norm(det[0, :2] - uv))
                if d <= max_px:
                    cands.append((d, di, pi, k))
    used_d, used_w = set(), set()
    for d, di, pi, k in sorted(cands):
        if di in used_d or (pi, k) in used_w:
            continue
        out[pi, k] = detections[di]
        used_d.add(di)
        used_w.add((pi, k))
    return out
