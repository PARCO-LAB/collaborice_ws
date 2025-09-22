import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose
from custom_msg.msg import Skeleton, SkeletonArray
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO
from message_filters import Subscriber, TimeSynchronizer

from visualization_msgs.msg import Marker, MarkerArray
import std_msgs.msg

import colorsys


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
    return int(r * 255), int(g * 255), int(b * 255)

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

class HumanPose3DEstimator(Node):
    def __init__(self):
        super().__init__('human_pose_3d_estimator')

        # Subscribers
        self.rgb_sub   = Subscriber(self, Image, '/camera/camera/color/image_raw')
        self.depth_sub = Subscriber(self, Image, '/camera/camera/aligned_depth_to_color/image_raw')
        self.info_sub  = Subscriber(self, CameraInfo, '/camera/camera/color/camera_info')

        self.ts = TimeSynchronizer([self.rgb_sub, self.depth_sub, self.info_sub],100)
        self.ts.registerCallback(self.callback)

        # Publishers
        # self.pose_pub = self.create_publisher(PoseArray, '/human_poses_3d', 10)
        self.image_pub = self.create_publisher(Image, '/pose_estimation_image', 10)
        self.skeleton_pub = self.create_publisher(SkeletonArray, '/human_poses', 10)

        # Utilities
        self.bridge = CvBridge()
        self.model = YOLO('yolov8n-pose.pt')  # Replace with your pose model
        print("Waiting for synchronized messages...")

    def callback(self, rgb_msg, depth_msg, info_msg):
        rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
        depth_image = self.bridge.imgmsg_to_cv2(depth_msg, '16UC1')
        K = np.array(info_msg.k).reshape(3, 3)

        results = self.model(rgb_image)

        skeleton_array = SkeletonArray()
        skeleton_array.header = rgb_msg.header  # Global header (timestamp + frame)

        for result in results:
            keypoints = result.keypoints.data.cpu().numpy()
            if keypoints.size == 0:
                continue

            for person_id, person_kpts in enumerate(keypoints):
                skeleton = Skeleton()
                skeleton.header = rgb_msg.header
                skeleton.person_id = person_id

                for idx, kpt in enumerate(person_kpts):
                    u, v, conf = int(kpt[0]), int(kpt[1]), kpt[2]
                    if conf < 0.5 or not (0 <= v < depth_image.shape[0]) or not (0 <= u < depth_image.shape[1]):
                        continue

                    z = depth_image[int(v), int(u)] / 1000.0
                    if z == 0:
                        continue

                    x = (u - K[0, 2]) * z / K[0, 0]
                    y = (v - K[1, 2]) * z / K[1, 1]

                    # Create Pose for this keypoint
                    pose = Pose()
                    pose.position.x = x
                    pose.position.y = y
                    pose.position.z = z
                    pose.orientation.w = 1.0  # identity quaternion

                    skeleton.keypoints.append(pose)
                    skeleton.keypoint_names.append(COCO_KEYPOINT_NAMES[idx])

                    # Draw on image
                    cv2.circle(rgb_image, (u, v), 3, id_to_color(person_id), -1)
                    cv2.putText(rgb_image, COCO_KEYPOINT_NAMES[idx], (u, v-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, id_to_color(person_id), 1)
                    # print("kp",cloud_points)

                # Add this skeleton to the array
                skeleton_array.skeletons.append(skeleton)

        # Publish skeletons
        self.skeleton_pub.publish(skeleton_array)

        # Publish annotated image
        img_msg = self.bridge.cv2_to_imgmsg(rgb_image, encoding='bgr8')
        img_msg.header = rgb_msg.header
        self.image_pub.publish(img_msg)

def main(args=None):
    rclpy.init(args=args)
    node = HumanPose3DEstimator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()