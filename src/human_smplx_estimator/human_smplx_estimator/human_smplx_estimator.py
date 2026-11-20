import os
import sys

# Multi-HMR's utils import pyrender, which needs a headless GL backend.
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import urllib.request

import cv2
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Pose
from message_filters import Subscriber, TimeSynchronizer
from sensor_msgs.msg import CameraInfo, Image

from custom_msg.msg import Skeleton, SkeletonArray, SmplxArray, SmplxPerson
from human_smplx_estimator.utils import find_multihmr

# Multi-HMR is cloned by hand next to this file (see README) and is not a pip package.
DEFAULT_MULTIHMR_PATH = find_multihmr()
CHECKPOINT_URL = 'https://download.europe.naverlabs.com/ComputerVision/MultiHMR/{}.pt'

# Same short COCO names used by human_pose_estimator / human_motion_refiner.
# Indices are SMPL-X joint indices; Nose and ears have no SMPL-X joint and are skipped.
SMPLX_TO_COCO = {
    'LEye': 23, 'REye': 24,
    'LShoulder': 16, 'RShoulder': 17, 'LElbow': 18, 'RElbow': 19,
    'LWrist': 20, 'RWrist': 21, 'LHip': 1, 'RHip': 2,
    'LKnee': 4, 'RKnee': 5, 'LAnkle': 7, 'RAnkle': 8,
}


class HumanSmplxEstimator(Node):
    def __init__(self):
        super().__init__('human_smplx_estimator')

        self.declare_parameter('multihmr_path', DEFAULT_MULTIHMR_PATH)
        self.declare_parameter('model_name', 'multiHMR_896_L')
        self.declare_parameter('det_thresh', 0.3)
        self.declare_parameter('nms_kernel_size', 3)
        self.declare_parameter('publish_coco_skeleton', True)
        multihmr_path = self.get_parameter('multihmr_path').value
        self.det_thresh = float(self.get_parameter('det_thresh').value)
        self.nms_kernel_size = int(self.get_parameter('nms_kernel_size').value)
        self.publish_coco = bool(self.get_parameter('publish_coco_skeleton').value)

        self.device = torch.device('cuda')
        self.model = self.load_model(multihmr_path, self.get_parameter('model_name').value)
        self.img_size = self.model.img_size

        self.rgb_sub = Subscriber(self, Image, '/camera/camera/color/image_raw')
        self.info_sub = Subscriber(self, CameraInfo, '/camera/camera/color/camera_info')
        self.ts = TimeSynchronizer([self.rgb_sub, self.info_sub], 100)
        self.ts.registerCallback(self.callback)

        self.smplx_pub = self.create_publisher(SmplxArray, '/human_smplx', 10)
        self.skeleton_pub = self.create_publisher(SkeletonArray, '/human_poses_smplx', 10)

        self.bridge = CvBridge()
        self.get_logger().info('Waiting for synchronized messages...')

    def load_model(self, multihmr_path, model_name):
        """Build Multi-HMR from its checkpoint (same logic as the repo's demo.py)."""
        if not os.path.isdir(multihmr_path):
            raise RuntimeError(f'Multi-HMR repo not found at {multihmr_path}: clone '
                               'https://github.com/naver/multi-hmr there (see README)')
        sys.path.insert(0, multihmr_path)
        # Multi-HMR resolves 'models/...' (SMPLX_NEUTRAL.npz, checkpoints) relative to the cwd.
        os.chdir(multihmr_path)
        from model import Model
        from utils import MEAN_PARAMS, SMPLX_DIR, CACHE_DIR_MULTIHMR

        smplx_fn = os.path.join(SMPLX_DIR, 'smplx', 'SMPLX_NEUTRAL.npz')
        if not os.path.isfile(smplx_fn):
            raise RuntimeError(f'{smplx_fn} not found: download SMPLX_NEUTRAL.npz from '
                               'https://smpl-x.is.tue.mpg.de (licence required)')
        if not os.path.isfile(MEAN_PARAMS):
            raise RuntimeError(f'{MEAN_PARAMS} not found: run the Multi-HMR demo once to download it')

        ckpt_path = os.path.join(CACHE_DIR_MULTIHMR, model_name + '.pt')
        if not os.path.isfile(ckpt_path):
            os.makedirs(CACHE_DIR_MULTIHMR, exist_ok=True)
            self.get_logger().info(f'Downloading checkpoint {model_name}...')
            urllib.request.urlretrieve(CHECKPOINT_URL.format(model_name), ckpt_path)

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        kwargs = dict(vars(ckpt['args']))
        kwargs['type'] = ckpt['args'].train_return_type
        kwargs['img_size'] = ckpt['args'].img_size[0]
        model = Model(**kwargs).to(self.device)
        model.load_state_dict(ckpt['model_state_dict'], strict=False)
        model.eval()
        return model

    def preprocess(self, bgr, info_msg):
        """Resize keeping aspect ratio, pad to a square (like demo.open_image) and adapt K."""
        from utils import normalize_rgb
        h, w = bgr.shape[:2]
        scale = self.img_size / max(h, w)
        new_w, new_h = round(w * scale), round(h * scale)
        resized = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (new_w, new_h))
        pad_x, pad_y = (self.img_size - new_w) // 2, (self.img_size - new_h) // 2
        square = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        square[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        k = np.array(info_msg.k).reshape(3, 3)
        K = np.eye(3, dtype=np.float32)
        K[0, 0], K[1, 1] = k[0, 0] * scale, k[1, 1] * scale
        K[0, 2], K[1, 2] = k[0, 2] * scale + pad_x, k[1, 2] * scale + pad_y

        x = torch.from_numpy(normalize_rgb(square)).unsqueeze(0).to(self.device)
        return x, torch.from_numpy(K).unsqueeze(0).to(self.device)

    def callback(self, rgb_msg, info_msg):
        bgr = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
        x, K = self.preprocess(bgr, info_msg)

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
            humans = self.model(x, is_training=False, nms_kernel_size=self.nms_kernel_size,
                                det_thresh=self.det_thresh, K=K)

        smplx_array = SmplxArray()
        smplx_array.header = rgb_msg.header
        skeleton_array = SkeletonArray()
        skeleton_array.header = rgb_msg.header

        # person_id is the per-frame detection index, NOT a stable identity (tracking is
        # done downstream by human_motion_refiner).
        for person_id, human in enumerate(humans):
            # 53 rotations x 3: global, 21 body, 15 left hand, 15 right hand, jaw
            rotvec = human['rotvec'].float().cpu().numpy().reshape(-1)
            j3d = human['j3d'].float().cpu().numpy()

            person = SmplxPerson()
            person.header = rgb_msg.header
            person.person_id = person_id
            person.score = float(human['scores'])
            person.betas = human['shape'].float().cpu().numpy().reshape(-1).tolist()
            person.global_orient = rotvec[:3].tolist()
            person.body_pose = rotvec[3:66].tolist()
            person.left_hand_pose = rotvec[66:111].tolist()
            person.right_hand_pose = rotvec[111:156].tolist()
            person.jaw_pose = rotvec[156:159].tolist()
            person.expression = human['expression'].float().cpu().numpy().reshape(-1).tolist()
            person.transl = human['transl_pelvis'].float().cpu().numpy().reshape(3).tolist()
            person.joints = [Point(x=float(j[0]), y=float(j[1]), z=float(j[2])) for j in j3d]
            smplx_array.persons.append(person)

            if self.publish_coco:
                skeleton = Skeleton()
                skeleton.header = rgb_msg.header
                skeleton.person_id = person_id
                for name, idx in SMPLX_TO_COCO.items():
                    pose = Pose()
                    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in j3d[idx])
                    pose.orientation.w = 1.0
                    skeleton.keypoints.append(pose)
                    skeleton.keypoint_names.append(name)
                skeleton_array.skeletons.append(skeleton)

        self.smplx_pub.publish(smplx_array)
        if self.publish_coco:
            self.skeleton_pub.publish(skeleton_array)


def main(args=None):
    rclpy.init(args=args)
    node = HumanSmplxEstimator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
