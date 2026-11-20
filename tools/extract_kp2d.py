#!/usr/bin/env python3
"""Extract COCO 2D body keypoints from the color stream of a ROS1 bag."""
import argparse
import os
import time

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from ultralytics import YOLO

TOPIC = '/device_0/sensor_1/Color_0/image/data'
SELECT = [5, 6, 7, 8, 9, 10, 11, 12]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bag')
    ap.add_argument('--model', default='yolov8x-pose.pt')
    ap.add_argument('--imgsz', type=int, default=1280)
    ap.add_argument('--out', default='data/h0t0_kp2d.npz')
    ap.add_argument('--batch', type=int, default=16)
    args = ap.parse_args()

    model = YOLO(args.model)
    kp_rows, boxes, stamps = [], [], []
    batch, batch_stamps = [], []
    check_image = None
    started = time.perf_counter()

    def infer():
        nonlocal check_image
        results = model.predict(batch, device=0, imgsz=args.imgsz, conf=0.1,
                                verbose=False)
        for i, result in enumerate(results):
            out = np.full((17, 3), np.nan, dtype=np.float32)
            out[:, 2] = 0.0
            bbox = np.full(4, np.nan, dtype=np.float32)
            if result.keypoints is not None and len(result.keypoints) > 0:
                xy = result.keypoints.xy.cpu().numpy()
                cf = result.keypoints.conf.cpu().numpy()
                best = int(np.argmax(cf[:, SELECT].mean(axis=1)))
                out[:, :2], out[:, 2] = xy[best], cf[best]
                bbox = result.boxes.xyxy[best].cpu().numpy().astype(np.float32)
            kp_rows.append(out)
            boxes.append(bbox)
            stamps.append(batch_stamps[i])
            if len(kp_rows) - 1 == 800:
                check_image = batch[i].copy()
                for j, (x, y, c) in enumerate(out):
                    if c > 0 and np.isfinite(x) and np.isfinite(y):
                        cv2.circle(check_image, (round(x), round(y)), 4, (0, 255, 0), -1)
                        cv2.putText(check_image, str(j), (round(x) + 4, round(y) - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        batch.clear()
        batch_stamps.clear()

    typestore = get_typestore(Stores.ROS1_NOETIC)
    with Reader(os.path.expanduser(args.bag)) as reader:
        conns = [c for c in reader.connections if c.topic == TOPIC]
        if not conns:
            raise SystemExit(f'No image connection for {TOPIC}')
        for conn, _, raw in reader.messages(connections=conns):
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            if msg.encoding != 'rgb8':
                raise ValueError(f'Expected rgb8, got {msg.encoding}')
            rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            batch.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            batch_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            if len(batch) >= args.batch:
                infer()
        if batch:
            infer()

    kp = np.asarray(kp_rows, dtype=np.float32)
    bbox = np.asarray(boxes, dtype=np.float32)
    stamps = np.asarray(stamps, dtype=np.float64)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, kp=kp, stamps=stamps, bbox=bbox)
    if check_image is not None:
        cv2.imwrite('data/kp2d_check.png', check_image)
    valid = np.isfinite(kp[:, 0, 0])
    shoulder_conf = kp[:, [5, 6], 2]
    elbow_conf = kp[:, [7, 8], 2]
    wrist_conf = kp[:, [9, 10], 2]
    elapsed = time.perf_counter() - started
    print(f'frames={len(kp)} detected={valid.mean():.4f} ({valid.sum()}/{len(kp)})')
    print(f'median confidence shoulders={np.nanmedian(shoulder_conf):.4f} '
          f'elbows={np.nanmedian(elbow_conf):.4f} wrists={np.nanmedian(wrist_conf):.4f}')
    print(f'throughput={len(kp)/elapsed:.2f} frames/s elapsed={elapsed:.1f}s')


if __name__ == '__main__':
    main()
