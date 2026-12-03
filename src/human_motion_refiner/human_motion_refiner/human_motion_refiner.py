import rclpy
from rclpy.node import Node
from message_filters import Subscriber, TimeSynchronizer
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point, Pose
from custom_msg.msg import SkeletonArray, Skeleton
import numpy as np

import colorsys

from scipy.optimize import linear_sum_assignment

from FLK import FLK


# Define keypoint names (COCO format for YOLOv8 pose model)
COCO_KEYPOINT_NAMES = [
    'Nose', 'LEye', 'REye', 'LEar', 'REar',
    'LShoulder', 'RShoulder', 'LElbow', 'RElbow',
    'LWrist', 'RWrist', 'LHip', 'RHip',
    'LKnee', 'RKnee', 'LAnkle', 'RAnkle'
]

# Define skeleton connections (pairs of indices into COCO_KEYPOINT_NAMES)
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),            # head
    (5, 6),                                    # shoulders
    (5, 7), (7, 9),                            # left arm
    (6, 8), (8, 10),                           # right arm
    (5, 11), (6, 12), (11, 12),                # torso/hips
    (11, 13), (13, 15),                        # left leg
    (12, 14), (14, 16)                         # right leg
]

def id_to_color(idx: int) -> tuple[int, int, int]:
    """
    Map an integer ID to a distinct RGB color.
    Args:
        idx: integer ID (0, 1, 2, ...)
    Returns:
        (R, G, B) tuple in range 0–255
    """
    # Use golden ratio to spread hues evenly
    golden_ratio_conjugate = 0.6180339887
    h = (idx * golden_ratio_conjugate) % 1.0  # hue
    s, v = 0.65, 0.95  # saturation & value
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return r, g, b

def mean_joint_distance(A, B):
    """Mean distance between the joints present (not NaN) in both (17, 3) skeletons; inf if none in common."""
    d = np.linalg.norm(A - B, axis=1)
    d = d[np.isfinite(d)]
    return float(d.mean()) if d.size else np.inf


class IdTracker:
    """Stable integer ids by Hungarian matching on the mean joint distance against the last skeleton of each track.
    A pair further than max_dist is not matched (new id). Unmatched tracks are kept for max_missed frames so that
    a person who reappears gets the old id back."""

    def __init__(self, max_dist=0.5, max_missed=30):
        self.max_dist, self.max_missed = max_dist, max_missed
        self.tracks = {}  # id -> [last skeleton (17, 3), frames missed]
        self.next_id = 0

    def update(self, skeletons):
        """List of (17, 3) skeletons -> list of ids, same order."""
        track_ids = list(self.tracks)
        ids = [None] * len(skeletons)
        if track_ids and skeletons:
            cost = np.array([[mean_joint_distance(self.tracks[t][0], X) for X in skeletons] for t in track_ids])
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e6))
            for r, c in zip(rows, cols):
                if cost[r, c] <= self.max_dist:
                    ids[c] = track_ids[r]
        matched = set(ids)
        for t in track_ids:
            if t not in matched:
                self.tracks[t][1] += 1
                if self.tracks[t][1] > self.max_missed:
                    del self.tracks[t]
        for i, X in enumerate(skeletons):
            if ids[i] is None:
                ids[i] = self.next_id
                self.next_id += 1
            self.tracks[ids[i]] = [X, 0]
        return ids


def make_skeleton_markerarray(skeletons: dict,  frame_id: str = "map",timestamp=rclpy.clock.Clock().now().to_msg()):
    """
    Convert dict of skeleton keypoints into a MarkerArray for RViz.

    Args:
        skeletons: dict {id: np.array(17x3)} keypoints in COCO order
        node: rclpy node (used for clock)
        frame_id: TF frame for markers

    Returns:
        visualization_msgs/MarkerArray
    """
    # arrays = []
    # Fill both markers
    r,g,b = 0.0 ,1.0 ,0.0

    # ---- LINE_LIST for bones ----
    bones = Marker()
    bones.header.frame_id = frame_id
    bones.header.stamp = timestamp
    bones.ns = "skeleton_bones"
    bones.id = 0
    bones.type = Marker.LINE_LIST
    bones.action = Marker.ADD
    bones.scale.x = 0.02  # line thickness
    bones.color.a = 1.0
    bones.color.r = r
    bones.color.g = g
    bones.color.b = b

    # ---- SPHERE_LIST for joints ----
    joints = Marker()
    joints.header.frame_id = frame_id
    joints.header.stamp = bones.header.stamp
    joints.ns = "skeleton_joints"
    joints.id = 1
    joints.type = Marker.SPHERE_LIST
    joints.action = Marker.ADD
    joints.scale.x = 0.05  # sphere diameter
    joints.scale.y = 0.05
    joints.scale.z = 0.05
    joints.color.a = 1.0
    joints.color.r = r
    joints.color.g = g
    joints.color.b = b
    marker_array = MarkerArray() 

    for skel_id, keypoints in skeletons.items():
        keypoints = np.array(keypoints)

        # Add bones
        for i, j in COCO_SKELETON:
            if np.any(np.isnan(keypoints[i])) or np.any(np.isnan(keypoints[j])):
                continue
            p1 = Point(x=float(keypoints[i][0]), y=float(keypoints[i][1]), z=float(keypoints[i][2]))
            p2 = Point(x=float(keypoints[j][0]), y=float(keypoints[j][1]), z=float(keypoints[j][2]))
            bones.points.append(p1)
            bones.points.append(p2)

        # Add joints
        for kp in keypoints:
            if np.any(np.isnan(kp)):
                continue
            joints.points.append(Point(x=float(kp[0]), y=float(kp[1]), z=float(kp[2])))

    marker_array.markers.append(bones)
    marker_array.markers.append(joints)
        # arrays.append(marker_array)

    return marker_array

class MotionRefiner(Node):
    def __init__(self):
        super().__init__('human_motion_refiner')
        # True (default): the input ids are already stable (smplx_realtime / smplx_offline), no re-tracking.
        # Set it to False for human_pose_estimator, whose person_id is only the detection index of the frame.
        self.use_input_ids = self.declare_parameter('use_input_ids', True).value
        self.max_distance = self.declare_parameter('max_distance', 3.0).value              # m, centroid depth
        self.max_predict_frames = self.declare_parameter('max_predict_frames', 10).value   # FLK predict() while missing
        self.tracker = IdTracker(max_dist=self.declare_parameter('max_match_dist', 0.5).value,
                                 max_missed=self.declare_parameter('max_lost_frames', 30).value)

        self.pose_sub = Subscriber(self, SkeletonArray, '/human_poses')
        self.rgb_sub =  Subscriber(self, Image, '/camera/camera/color/image_raw')

        self.ts = TimeSynchronizer([self.rgb_sub, self.pose_sub],100)
        self.ts.registerCallback(self.callback)

        self.refined_pose_pub = self.create_publisher(SkeletonArray, '/human_poses_refined', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/visualization_skeletons', 10)

        print("Waiting for synchronized messages...")

        self.skeletons = {}  # id -> [FLK, frames missed]

    def callback(self, rgb_msg, pose_msg):
        data = {}
        for person in pose_msg.skeletons:
            X = data.setdefault(int(person.person_id), np.full((len(COCO_KEYPOINT_NAMES), 3), np.nan))
            for kp, kp_label in zip(person.keypoints, person.keypoint_names):
                X[COCO_KEYPOINT_NAMES.index(kp_label)] = [kp.position.x, kp.position.y, kp.position.z]

        # Remove skeletons without joints or whose centroid is more than max_distance metres away
        data = {k: X for k, X in data.items()
                if np.isfinite(X).any() and np.nanmean(X[:, 2]) <= self.max_distance}

        # Stable ids
        ids = list(data) if self.use_input_ids else self.tracker.update(list(data.values()))
        measured = dict(zip(ids, data.values()))

        # Filtering time: correct() with a measurement, predict() for a short while when a person is missing
        now = {}
        for person_id, X in measured.items():
            if person_id not in self.skeletons:
                print(person_id, 'is new')
                flk = FLK(fs=30, skeleton=X.ravel().copy(), keypoints=COCO_KEYPOINT_NAMES, latency=0,
                          ema_filter_value=0.5)
                flk.akf.is_RNN_enabled = False
                self.skeletons[person_id] = [flk, 0]
                now[person_id] = X
            else:
                self.skeletons[person_id][1] = 0
                now[person_id] = np.array(self.skeletons[person_id][0].correct(X.ravel().copy()),
                                          dtype=float).reshape(-1, 3)
        for person_id in list(self.skeletons):
            if person_id in measured:
                continue
            self.skeletons[person_id][1] += 1
            if self.skeletons[person_id][1] > self.max_predict_frames:
                del self.skeletons[person_id]
            else:
                now[person_id] = np.array(self.skeletons[person_id][0].predict(), dtype=float).reshape(-1, 3)

        # Publish result as SkeletonArray (empty when nobody is there, so that consumers and RViz clear)
        skeleton_array = SkeletonArray()
        skeleton_array.header = rgb_msg.header  # Global header (timestamp + frame)
        for person_id in sorted(now):
            keypoints = now[person_id]
            skeleton = Skeleton()
            skeleton.header = rgb_msg.header
            skeleton.person_id = int(person_id)
            for idx,name in enumerate(COCO_KEYPOINT_NAMES):
                if np.isnan(keypoints[idx]).any():
                    continue
                # Create Pose for this keypoint
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = (float(v) for v in keypoints[idx])
                pose.orientation.w = 1.0  # identity quaternion
                skeleton.keypoints.append(pose)
                skeleton.keypoint_names.append(name)
            skeleton_array.skeletons.append(skeleton)
        self.refined_pose_pub.publish(skeleton_array)

        # Publish for RVIZ
        makers = make_skeleton_markerarray(now, frame_id="camera", timestamp=pose_msg.header.stamp)
        self.marker_pub.publish(makers)


def main(args=None):
    rclpy.init(args=args)
    node = MotionRefiner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
