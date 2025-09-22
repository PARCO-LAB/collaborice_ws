import rclpy
from rclpy.node import Node
from message_filters import Subscriber, TimeSynchronizer
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from custom_msg.msg import SkeletonArray, Skeleton
import numpy as np
from cv_bridge import CvBridge
import cv2

import colorsys

from scipy.optimize import linear_sum_assignment

from FLK import FLK


# Define keypoint names (COCO format for YOLOv8 pose model)
COCO_KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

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

def compute_distance(A,B):
    distances = np.zeros(A.shape[0])
    for i in range(A.shape[0]):
        distances[i] = np.linalg.norm(A[i,:]-B[i,:])
    return np.nanmean(distances), distances

# Global variables useful for hungarian matching
lost_ext = {}
max_id = -1
prev = None

def hugarian_tracking(prev_ext,now_ext):
    global lost_ext, max_id
    n_prev = list(prev_ext.keys())
    n_now = list(now_ext.keys())
    
    prev = np.array(list(prev_ext.values()))
    now = np.array(list(now_ext.values()))
    
    # lost_ext = {} # temp

    if lost_ext:
        n_prev += list(lost_ext.keys())
        lost = np.array(list(lost_ext.values()))
        if prev.shape[0] == 0:
            prev = lost
        else:
            prev = np.vstack((prev,lost))
        for key, value in lost_ext.items():
            prev_ext[key] = value
        lost_ext = {}
    
    max_id = max([int(n) for n in n_prev]+[int(n) for n in n_prev])
    cost_matrix = np.full((np.max([len(n_prev),len(n_now)]),np.max([len(n_prev),len(n_now)])),  np.nan)
    for i in range(len(n_prev)):
        for j in range(len(n_now)):
                A = prev[i,:,:3]
                B = now[j,:,:3]
                cost_matrix[i,j], _ = compute_distance(A,B)
    if not np.all(np.isnan(cost_matrix)):
        cost_matrix = np.nan_to_num(cost_matrix,nan=np.nanmax(cost_matrix))
    else:
        cost_matrix = np.nan_to_num(cost_matrix,nan=10)
    
    cost_matrix[cost_matrix > 0.5] += 1
    row_indices, col_indices = linear_sum_assignment(cost_matrix)    

    for j in row_indices:
        # it means it's fake so it's lost
        if col_indices[j] >= len(n_now):
            # lost.append(prev[j,:]) 
            lost_ext[n_prev[j]] = prev_ext[n_prev[j]]
        elif j >= len(n_prev):
            now_ext[str(max_id + 1)] = now_ext.pop(n_now[col_indices[j]])
        else:    
            now_ext[n_prev[j]] = now_ext.pop(n_now[col_indices[j]])
    return now_ext


def make_skeleton_markers(skeletons: dict, frame_id: str = "map",timestamp = rclpy.clock.Clock().now().to_msg()):
    """
    Convert dict of skeleton keypoints into Marker messages for RViz.

    Args:
        skeletons: dict {id: np.array(17x3)} keypoints in COCO order
        frame_id: TF frame to use for RViz markers

    Returns:
        list of visualization_msgs/Marker
    """
    markers = []
    for skel_id, keypoints in skeletons.items():
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = timestamp
        marker.ns = "skeleton"
        marker.id = int(skel_id)
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.scale.x = 0.02  # line thickness
        r,g,b = id_to_color(int(skel_id))
        marker.color.r = r
        marker.color.g = g
        marker.color.b = b
        marker.color.a = 1.0

        # Add skeleton lines
        for i, j in COCO_SKELETON:
            if np.any(np.isnan(keypoints[i])) or np.any(np.isnan(keypoints[j])):
                continue
            p1 = Point(x=float(keypoints[i][0]), y=float(keypoints[i][1]), z=float(keypoints[i][2]))
            p2 = Point(x=float(keypoints[j][0]), y=float(keypoints[j][1]), z=float(keypoints[j][2]))
            marker.points.append(p1)
            marker.points.append(p2)

        markers.append(marker)

    return markers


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
    marker_array = MarkerArray()        
    for skel_id, keypoints in skeletons.items():

        keypoints = np.array(keypoints)
        r,g,b = id_to_color(int(skel_id))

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
        self.pose_sub = Subscriber(self, SkeletonArray, '/human_poses')
        self.rgb_sub =  Subscriber(self, Image, '/camera/camera/color/image_raw')
        
        self.ts = TimeSynchronizer([self.rgb_sub, self.pose_sub],100)
        self.ts.registerCallback(self.callback)
        
        self.refined_pose_pub = self.create_publisher(SkeletonArray, '/human_poses_refined', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/visualization_skeletons', 10)
        
        self.bridge = CvBridge()
        print("Waiting for synchronized messages...")

        self.skeletons = {}

    def callback(self, rgb_msg, pose_msg):
        global prev
        rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')

        data = {}
        for i,person in enumerate(pose_msg.skeletons):
            person_id = person.person_id
            if person_id not in data.keys():
                empty = np.empty((len(COCO_KEYPOINT_NAMES),3))
                empty[:] = np.nan
                data[person_id] = empty
            for j,kp in enumerate(person.keypoints):
                kp_label = person.keypoint_names[j]
                kp_id = COCO_KEYPOINT_NAMES.index(kp_label)
                data[person_id][kp_id,:] = [kp.position.x,
                                            kp.position.y,
                                            kp.position.z]
        
        # Remove skeletons which centroids that are more than 3 meters
        persons_to_remove = []
        for person in data.keys(): # Iterate over a copy of keys to allow modification during iteration
            centroid = np.nanmean(data[person],axis=0)
            if centroid[2] > 3:
                persons_to_remove.append(person)
        for person in persons_to_remove:
            data.pop(person)
        now = {}

        if data:    
            # Hungarian tracking algorithm
            now = data
            if now == {}:
                return
            if prev is not None:
                now = hugarian_tracking(prev,now)
            prev = now
        
        if now:
            # Filtering time
            for incoming_id, incoming_measures in now.items():
                incoming_measures = incoming_measures.reshape(-1, 1)
                if incoming_id not in list(self.skeletons.keys()):
                    print(incoming_id,'is new')
                    flk = FLK( fs=30, skeleton=incoming_measures, keypoints=COCO_KEYPOINT_NAMES,latency=0)
                    flk.akf.is_RNN_enabled = False
                    self.skeletons[incoming_id] = flk
                else:
                    if np.any(incoming_measures):
                        filtered_skeleton = self.skeletons[incoming_id].correct(incoming_measures)
                    else:
                        filtered_skeleton = self.skeletons[incoming_id].predict()
                    now[incoming_id] = np.array(filtered_skeleton).reshape(-1,3)
            
            # Publish the filtered results 
            # markers = make_skeleton_markerarray(now, frame_id="camera", timestamp=pose_msg.header.stamp)
            # for marker in markers:
            #     self.marker_pub.publish(marker)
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
