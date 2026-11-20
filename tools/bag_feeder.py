"""Replay the color stream of a librealsense ROS 1 .bag into ROS 2 topics.

librealsense bags store a single color CameraInfo with stamp 0, while the nodes of this
workspace use an exact-time TimeSynchronizer, so CameraInfo is republished with the stamp of
every image. With --record-dir the outputs of human_smplx_estimator (/human_smplx and
/human_poses_smplx) are also captured: summary.json plus a few overlay PNGs (SMPL-X joint
indices and COCO joints projected on the frame), handy to check indices and latency.

Usage (ROS env and project venv active, human_smplx_estimator running):
    python tools/bag_feeder.py ~/nas/INDE/LAM/raw/rosbag/h0t0.bag --max-frames 200 --rate 15 \
        --record-dir out
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from sensor_msgs.msg import CameraInfo, Image

OVERLAY_AT = (1, 5, 40, 120)  # n-th output message to dump as an overlay PNG


def stamp_ns(header):
    return header.stamp.sec * 10**9 + header.stamp.nanosec


class BagFeeder(Node):
    def __init__(self, prefix, record_dir):
        super().__init__('bag_feeder')
        prefix = prefix.rstrip('/')
        self.img_pub = self.create_publisher(Image, prefix + '/color/image_raw', 10)
        self.info_pub = self.create_publisher(CameraInfo, prefix + '/color/camera_info', 10)
        self.depth_pub = self.create_publisher(Image, prefix + '/aligned_depth_to_color/image_raw', 10)
        self.record_dir = record_dir
        self.K = None  # (fx, fy, cx, cy)
        self.frames, self.sent_at = {}, {}
        self.results = {'smplx': [], 'coco': []}
        if record_dir:
            # custom_msg is only needed when recording
            from custom_msg.msg import SkeletonArray, SmplxArray
            os.makedirs(record_dir, exist_ok=True)
            self.create_subscription(SmplxArray, '/human_smplx', self.on_smplx, 10)
            self.create_subscription(SkeletonArray, '/human_poses_smplx', self.on_coco, 10)

    def project(self, x, y, z):
        fx, fy, cx, cy = self.K
        return int(fx * x / z + cx), int(fy * y / z + cy)

    def on_smplx(self, msg):
        key = stamp_ns(msg.header)
        self.results['smplx'].append({
            'latency': time.time() - self.sent_at.get(key, np.nan),
            'n': len(msg.persons),
            'n_joints': [len(p.joints) for p in msg.persons],
            'n_body': [len(p.body_pose) for p in msg.persons],
            'n_betas': [len(p.betas) for p in msg.persons],
            'transl': [list(p.transl) for p in msg.persons]})
        n = len(self.results['smplx'])
        if n in OVERLAY_AT and key in self.frames:
            for pi, person in enumerate(msg.persons):
                img = self.frames[key].copy()
                for idx, j in enumerate(person.joints):
                    if j.z <= 0:
                        continue
                    u, v = self.project(j.x, j.y, j.z)
                    cv2.circle(img, (u, v), 3, (0, 255, 0), -1)
                    if idx < 25:
                        cv2.putText(img, str(idx), (u + 3, v - 3), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4, (0, 0, 255), 1)
                cv2.imwrite(f'{self.record_dir}/smplx_joints_{n:03d}_p{pi}.png', img)

    def on_coco(self, msg):
        key = stamp_ns(msg.header)
        self.results['coco'].append({
            'n': len(msg.skeletons),
            'names': [list(s.keypoint_names) for s in msg.skeletons][:1]})
        n = len(self.results['coco'])
        if n in OVERLAY_AT and key in self.frames:
            img = self.frames[key].copy()
            for skeleton in msg.skeletons:
                for name, pose in zip(skeleton.keypoint_names, skeleton.keypoints):
                    p = pose.position
                    u, v = self.project(p.x, p.y, p.z)
                    cv2.circle(img, (u, v), 4, (0, 255, 255), -1)
                    cv2.putText(img, name, (u + 4, v - 4), cv2.FONT_HERSHEY_SIMPLEX,
                                0.4, (255, 255, 0), 1)
            cv2.imwrite(f'{self.record_dir}/coco_{n:03d}.png', img)

    def write_summary(self, frames_sent):
        smplx = self.results['smplx']
        lat = [x['latency'] for x in smplx if not np.isnan(x['latency'])]
        persons = [x['n'] for x in smplx]
        summary = {
            'frames_sent': frames_sent,
            'smplx_msgs': len(smplx),
            'coco_msgs': len(self.results['coco']),
            'persons_per_frame_hist': {str(k): int(v) for k, v in
                                       zip(*np.unique(persons, return_counts=True))},
            'latency_median_ms': 1000 * float(np.median(lat)) if lat else None,
            'latency_p95_ms': 1000 * float(np.percentile(lat, 95)) if lat else None,
            'joint_counts': sorted({n for x in smplx for n in x['n_joints']}),
            'body_pose_len': sorted({n for x in smplx for n in x['n_body']}),
            'betas_len': sorted({n for x in smplx for n in x['n_betas']}),
            'coco_names': self.results['coco'][0]['names'] if self.results['coco'] else None,
            'first_transl': next((x['transl'] for x in smplx if x['n']), None)}
        path = os.path.join(self.record_dir, 'summary.json')
        with open(path, 'w') as f:
            json.dump(summary, f, indent=1, default=float)
        print(json.dumps(summary, indent=1, default=float))


def read_camera_info(reader, typestore):
    for conn, _, raw in reader.messages(
            connections=[c for c in reader.connections
                         if c.topic.endswith('Color_0/info/camera_info')]):
        m = typestore.deserialize_ros1(raw, conn.msgtype)
        info = CameraInfo()
        info.width, info.height = m.width, m.height
        info.k = [float(v) for v in m.K]
        info.d = [float(v) for v in m.D]
        info.distortion_model = m.distortion_model
        info.header.frame_id = 'camera'
        return info
    raise SystemExit('No color camera_info found in the bag (expected a librealsense bag)')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bag')
    parser.add_argument('--max-frames', type=int, default=0, help='0 = whole bag')
    parser.add_argument('--rate', type=float, default=15.0, help='publishing rate in Hz')
    parser.add_argument('--start-delay', type=float, default=120.0,
                        help='max seconds to wait for a subscriber before starting')
    parser.add_argument('--record-dir', help='also record the estimator outputs here')
    parser.add_argument('--topic-prefix', default='/camera/camera')
    parser.add_argument('--aligned-depth', help='colour-aligned depth video (.npy, uint16 mm, one frame per colour frame, '
                        'from tools/align_depth.py): also published on <prefix>/aligned_depth_to_color/image_raw')
    parser.add_argument('--preload', action='store_true', help='build all messages in memory first, then publish at an exact '
                        'rate (needs ~2 MB per frame); use it to test real-time rates')
    parser.add_argument('--stride', type=int, default=1, help='publish every n-th frame (60 fps bag -> 30 Hz with 2)')
    args = parser.parse_args()
    if args.rate <= 0 or args.max_frames < 0:
        parser.error('--rate must be positive and --max-frames non-negative')

    typestore = get_typestore(Stores.ROS1_NOETIC)
    depth_video = np.load(args.aligned_depth, mmap_mode='r') if args.aligned_depth else None
    rclpy.init()
    node = BagFeeder(args.topic_prefix, args.record_dir)
    sent = 0
    try:
        with Reader(os.path.expanduser(args.bag)) as reader:
            info = read_camera_info(reader, typestore)
            node.K = (info.k[0], info.k[4], info.k[2], info.k[5])

            t0 = time.time()
            while node.img_pub.get_subscription_count() == 0 and time.time() - t0 < args.start_delay:
                rclpy.spin_once(node, timeout_sec=0.2)
            print('subscribers:', node.img_pub.get_subscription_count(), flush=True)

            image_conns = [c for c in reader.connections if c.topic.endswith('Color_0/image/data')]
            if not image_conns:
                raise SystemExit('No color frames found in the bag')
            period = 1.0 / args.rate

            def build(conn, raw, frame_idx):
                m = typestore.deserialize_ros1(raw, conn.msgtype)
                msg = Image()
                msg.header.stamp.sec = m.header.stamp.sec
                msg.header.stamp.nanosec = m.header.stamp.nanosec
                msg.header.frame_id = 'camera'
                msg.height, msg.width, msg.encoding = m.height, m.width, m.encoding
                msg.step, msg.is_bigendian = m.step, m.is_bigendian
                msg.data = bytes(m.data)
                dmsg = None
                if depth_video is not None:
                    d = np.ascontiguousarray(depth_video[frame_idx])
                    dmsg = Image()
                    dmsg.header = msg.header
                    dmsg.height, dmsg.width, dmsg.encoding = d.shape[0], d.shape[1], '16UC1'
                    dmsg.step, dmsg.is_bigendian = d.shape[1] * 2, 0
                    dmsg.data = d.tobytes()
                return msg, dmsg

            def frames():
                n_built = 0
                for frame_idx, (conn, _, raw) in enumerate(reader.messages(connections=image_conns)):
                    if args.max_frames and n_built >= args.max_frames:
                        return
                    if frame_idx % args.stride:
                        continue
                    n_built += 1
                    yield build(conn, raw, frame_idx)

            source = list(frames()) if args.preload else frames()
            if args.preload:
                print(f'preloaded {len(source)} frames', flush=True)
            t_next = time.perf_counter()
            for msg, dmsg in source:
                key = stamp_ns(msg.header)
                if args.record_dir and msg.encoding == 'rgb8':
                    rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
                    node.frames[key] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    if len(node.frames) > 300:  # keep memory bounded on long bags
                        node.frames.pop(next(iter(node.frames)))
                info.header.stamp = msg.header.stamp
                node.sent_at[key] = time.time()
                node.img_pub.publish(msg)
                node.info_pub.publish(info)
                if dmsg is not None:
                    node.depth_pub.publish(dmsg)
                sent += 1
                t_next += period
                while time.perf_counter() < t_next:
                    rclpy.spin_once(node, timeout_sec=0.002)
        if args.record_dir:
            end = time.time() + 10  # drain late outputs
            while time.time() < end:
                rclpy.spin_once(node, timeout_sec=0.1)
            node.write_summary(sent)
        print(f'Published {sent} color frames')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
