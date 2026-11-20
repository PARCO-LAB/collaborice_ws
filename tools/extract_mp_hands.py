#!/usr/bin/env python3
"""Extract sparse MediaPipe 2D hand landmarks from a ROS1 RGB bag."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

TOPIC = "/device_0/sensor_1/Color_0/image/data"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--kp2d", required=True)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--out", default="data/hands_eval/mp_hands.npz")
    args = ap.parse_args()
    if args.every < 1: ap.error("--every must be positive")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    model = Path(__file__).resolve().parents[1] / "data/hands_eval/hand_landmarker.task"
    if not model.is_file(): raise FileNotFoundError(f"MediaPipe model missing: {model}")
    kp = np.load(args.kp2d)["kp"]
    frames, all_lm, all_score = [], [], []
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=0.3)
    ts = get_typestore(Stores.ROS1_NOETIC)
    with vision.HandLandmarker.create_from_options(options) as detector, Reader(args.bag) as reader:
        conns = [c for c in reader.connections if c.topic == TOPIC]
        if not conns: raise RuntimeError(f"Topic not found: {TOPIC}")
        count = 0
        for conn, _, raw in reader.messages(connections=conns):
            idx = count; count += 1
            if idx % args.every: continue
            msg = ts.deserialize_ros1(raw, conn.msgtype)
            image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width*3].reshape(msg.height,msg.width,3).copy()
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
            lm = np.full((2,21,3), np.nan, np.float32); score = np.full(2,np.nan,np.float32)
            # Assign each detection to the nearest COCO wrist within 80 px; no wrist reused.
            hands = []
            for j, points in enumerate(result.hand_landmarks):
                arr = np.array([[p.x*msg.width,p.y*msg.height,p.z] for p in points],np.float32)
                hands.append((arr, float(result.handedness[j][0].score)))
            wrists = [kp[idx,9,:2], kp[idx,10,:2]] if idx < len(kp) else [None,None]
            candidates=[]
            for h,(arr,sc) in enumerate(hands):
                for side,w in enumerate(wrists):
                    if w is not None and np.isfinite(w).all():
                        d=float(np.linalg.norm(arr[0,:2]-w))
                        if d <= 80: candidates.append((d,h,side))
            used_h=set(); used_s=set()
            for _,h,side in sorted(candidates):
                if h in used_h or side in used_s: continue
                lm[side]=hands[h][0]; score[side]=hands[h][1]; used_h.add(h); used_s.add(side)
            frames.append(idx); all_lm.append(lm); all_score.append(score)
            if idx in (800, 0):
                vis=image.copy()
                for side,label,color in ((0,'L',(0,255,0)),(1,'R',(0,0,255))):
                    if np.isfinite(lm[side,0,0]):
                        for x,y,_ in lm[side]: cv2.circle(vis,(round(float(x)),round(float(y))),3,color,-1)
                        x,y=lm[side,0,:2].astype(int); cv2.putText(vis,label,(x+6,y-6),cv2.FONT_HERSHEY_SIMPLEX,.8,color,2)
                cv2.imwrite(str(out.parent/f"mp_check_{idx}.png"),vis)
    np.savez_compressed(out, frames=np.asarray(frames,np.int32), lm=np.asarray(all_lm,np.float32), score=np.asarray(all_score,np.float32))
    print(f"frames={len(frames)} left={np.isfinite(np.asarray(all_score)[:,0]).sum()} right={np.isfinite(np.asarray(all_score)[:,1]).sum()}")
    valid=np.asarray(all_score); print(f"median_score={np.nanmedian(valid):.4f}" if np.isfinite(valid).any() else "median_score=nan")
if __name__ == '__main__': main()
