"""Multi-HMR inference wrapper (no ROS): model loading, image/intrinsics preprocessing, per-person numpy outputs."""
import os
import sys
import urllib.request

import cv2
import numpy as np
import torch

from .utils import find_multihmr

CHECKPOINT_URL = 'https://download.europe.naverlabs.com/ComputerVision/MultiHMR/{}.pt'


class MultiHMRRunner:
    def __init__(self, model_name='multiHMR_672_S', multihmr_path=None, device='cuda', log=print):
        self.device = torch.device(device)
        self.log = log
        path = multihmr_path or find_multihmr()
        if not os.path.isdir(path):
            raise RuntimeError(f'Multi-HMR repo not found at {path}: clone https://github.com/naver/multi-hmr there (see README)')
        sys.path.insert(0, path)
        os.chdir(path)  # Multi-HMR resolves 'models/...' relative to the cwd
        from model import Model
        from utils import MEAN_PARAMS, SMPLX_DIR, CACHE_DIR_MULTIHMR, normalize_rgb
        self._normalize = normalize_rgb
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        smplx_fn = os.path.join(SMPLX_DIR, 'smplx', 'SMPLX_NEUTRAL.npz')
        if not os.path.isfile(smplx_fn):
            raise RuntimeError(f'{smplx_fn} not found: download SMPLX_NEUTRAL.npz from https://smpl-x.is.tue.mpg.de (licence required)')
        if not os.path.isfile(MEAN_PARAMS):
            raise RuntimeError(f'{MEAN_PARAMS} not found: see README (download smpl_mean_params.npz)')
        ckpt_path = os.path.join(CACHE_DIR_MULTIHMR, model_name + '.pt')
        if not os.path.isfile(ckpt_path):
            os.makedirs(CACHE_DIR_MULTIHMR, exist_ok=True)
            log(f'Downloading checkpoint {model_name}...')
            urllib.request.urlretrieve(CHECKPOINT_URL.format(model_name), ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        kwargs = dict(vars(ckpt['args']))
        kwargs['type'] = ckpt['args'].train_return_type
        kwargs['img_size'] = ckpt['args'].img_size[0]
        self.model = Model(**kwargs).to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict'], strict=False)
        self.model.eval()
        self.img_size = self.model.img_size

    def preprocess(self, bgr, k):
        """Resize keeping the aspect ratio, pad to a square (black), normalise on the GPU, adapt the intrinsics k (3x3)."""
        h, w = bgr.shape[:2]
        scale = self.img_size / max(h, w)
        new_w, new_h = round(w * scale), round(h * scale)
        pad_x, pad_y = (self.img_size - new_w) // 2, (self.img_size - new_h) // 2
        img = torch.from_numpy(np.ascontiguousarray(bgr)).to(self.device, non_blocking=True)
        img = img.permute(2, 0, 1).flip(0).float().unsqueeze(0)                       # BGR->RGB, (1,3,h,w) 0..255
        img = torch.nn.functional.interpolate(img, size=(new_h, new_w), mode='bilinear', align_corners=False).round()
        square = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
        square[:, :, pad_y:pad_y + new_h, pad_x:pad_x + new_w] = img
        x = (square / 255.0 - self._mean) / self._std
        kk = np.eye(3, dtype=np.float32)
        kk[0, 0], kk[1, 1] = k[0, 0] * scale, k[1, 1] * scale
        kk[0, 2], kk[1, 2] = k[0, 2] * scale + pad_x, k[1, 2] * scale + pad_y
        return x, torch.from_numpy(kk).unsqueeze(0).to(self.device)

    def preprocess_cpu(self, bgr, k):
        """Reference implementation (same as Multi-HMR's demo), kept for checks."""
        h, w = bgr.shape[:2]
        scale = self.img_size / max(h, w)
        new_w, new_h = round(w * scale), round(h * scale)
        resized = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (new_w, new_h))
        pad_x, pad_y = (self.img_size - new_w) // 2, (self.img_size - new_h) // 2
        square = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        square[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        x = torch.from_numpy(self._normalize(square)).unsqueeze(0).to(self.device)
        return x

    def infer(self, bgr, k, det_thresh=0.3, nms_kernel_size=3):
        """Returns a list of dicts (camera frame, metres): score, rotvec (159,) = 53 rotations [global, 21 body,
        15 left hand, 15 right hand, jaw], betas, expression, pelvis (3,), j3d (127,3)."""
        x, kk = self.preprocess(bgr, k)
        with torch.no_grad(), torch.autocast('cuda', enabled=True):
            humans = self.model(x, is_training=False, nms_kernel_size=int(nms_kernel_size), det_thresh=det_thresh, K=kk)
        out = []
        for h in humans:
            f = lambda key: h[key].float().cpu().numpy()
            out.append(dict(score=float(h['scores']), rotvec=f('rotvec').reshape(-1).astype(np.float64),
                            betas=f('shape').reshape(-1).astype(np.float64),
                            expression=f('expression').reshape(-1).astype(np.float64),
                            pelvis=f('transl_pelvis').reshape(3).astype(np.float64),
                            j3d=f('j3d').astype(np.float64)))
        return out
