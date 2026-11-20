"""ROS helpers shared by the real-time and offline SMPL-X nodes."""
import numpy as np
from geometry_msgs.msg import Point, Pose
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import CameraInfo, Image

from custom_msg.msg import Skeleton, SmplxPerson

# Same short COCO names used by human_pose_estimator / human_motion_refiner (indices = SMPL-X joints).
SMPLX_TO_COCO = {
    'LEye': 23, 'REye': 24, 'LShoulder': 16, 'RShoulder': 17, 'LElbow': 18, 'RElbow': 19,
    'LWrist': 20, 'RWrist': 21, 'LHip': 1, 'RHip': 2, 'LKnee': 4, 'RKnee': 5, 'LAnkle': 7, 'RAnkle': 8,
}


def stamp_seconds(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def intrinsics(info_msg):
    k = np.array(info_msg.k, dtype=np.float64).reshape(3, 3)
    return k, (k[0, 0], k[1, 1], k[0, 2], k[1, 2])


def make_inputs(node, callback, rgb_topic, info_topic, depth_topic, use_depth, slop=0.02, queue=10, qos_depth=10):
    """RGB + CameraInfo (+ aligned depth) synchronised with an approximate-time policy.
    The callback receives (rgb, info, depth_or_None)."""
    subs = [Subscriber(node, Image, rgb_topic, qos_profile=qos_depth),
            Subscriber(node, CameraInfo, info_topic, qos_profile=qos_depth)]
    if use_depth:
        subs.append(Subscriber(node, Image, depth_topic, qos_profile=qos_depth))
    sync = ApproximateTimeSynchronizer(subs, queue, slop)
    sync.registerCallback((lambda r, i, d: callback(r, i, d)) if use_depth else (lambda r, i: callback(r, i, None)))
    return subs, sync


def person_message(header, person_id, score, betas, expression, global_orient, body_pose, left_hand, right_hand, jaw,
                   pelvis, joints):
    p = SmplxPerson()
    p.header = header
    p.person_id = int(person_id)
    p.score = float(score)
    p.betas = np.asarray(betas, dtype=np.float32).tolist()
    p.expression = np.asarray(expression, dtype=np.float32).tolist()
    p.global_orient = np.asarray(global_orient, dtype=np.float32).reshape(-1).tolist()
    p.body_pose = np.asarray(body_pose, dtype=np.float32).reshape(-1).tolist()
    p.left_hand_pose = np.asarray(left_hand, dtype=np.float32).reshape(-1).tolist()
    p.right_hand_pose = np.asarray(right_hand, dtype=np.float32).reshape(-1).tolist()
    p.jaw_pose = np.asarray(jaw, dtype=np.float32).reshape(-1).tolist()
    p.transl = np.asarray(pelvis, dtype=np.float32).reshape(3).tolist()
    p.joints = [Point(x=float(j[0]), y=float(j[1]), z=float(j[2])) for j in joints]
    return p


def coco_skeleton(header, person_id, joints):
    s = Skeleton()
    s.header = header
    s.person_id = int(person_id)
    for name, idx in SMPLX_TO_COCO.items():
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in joints[idx])
        pose.orientation.w = 1.0
        s.keypoints.append(pose)
        s.keypoint_names.append(name)
    return s
