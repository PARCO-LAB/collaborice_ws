#!/usr/bin/env python3
"""Align the depth stream of a librealsense ROS 1 bag to its colour frames.

usage (project venv): python tools/align_depth.py bag.bag --out-prefix data/name_depth [--max-frames N]
Writes <prefix>.npy (uint16 millimetres, shape (n_colour_frames, H, W), 0 = invalid, colour frame order, the depth frame with the nearest
header stamp is used for each colour frame) and <prefix>_stamps.npy (colour stamps in seconds).

Intrinsics (K_d, K_c), the stream extrinsics (tf of each stream with respect to a common reference), the image sizes and the depth unit are
read from the bag. A depth point p_d maps to the colour frame as p_c = R_c^T (R_d p_d + t_d - t_c), then it is projected with K_c; the nearest
point wins per colour pixel and isolated 1-pixel holes are filled with the median of at least 5 valid neighbours.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

PREFIX = '/device_0/sensor_{}/{}_0/'
COLOR = PREFIX.format(1, 'Color') + 'image/data'
DEPTH = PREFIX.format(0, 'Depth') + 'image/data'
TOPICS = dict(kd=PREFIX.format(0, 'Depth') + 'info/camera_info', kc=PREFIX.format(1, 'Color') + 'info/camera_info',
              td=PREFIX.format(0, 'Depth') + 'tf/0', tc=PREFIX.format(1, 'Color') + 'tf/0',
              unit='/device_0/sensor_0/option/Depth_Units/value')


def quat_to_rot(q):
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_calibration(bag, typestore):
    """First message of each calibration topic."""
    found = {}
    with Reader(bag) as reader:
        by_topic = {c.topic: c for c in reader.connections}
        for key, topic in TOPICS.items():
            if topic not in by_topic:
                raise RuntimeError(f'topic {topic} not found in {bag}: not a librealsense recording?')
            conn = by_topic[topic]
            for _, _, raw in reader.messages(connections=[conn]):
                found[key] = typestore.deserialize_ros1(raw, conn.msgtype)
                break
    tf = lambda m: (quat_to_rot([m.rotation.x, m.rotation.y, m.rotation.z, m.rotation.w]),
                    np.array([m.translation.x, m.translation.y, m.translation.z]))
    r_d, t_d = tf(found['td'])
    r_c, t_c = tf(found['tc'])
    return dict(KD=np.array(found['kd'].K, dtype=np.float64).reshape(3, 3), KC=np.array(found['kc'].K, dtype=np.float64).reshape(3, 3),
                R=r_c.T @ r_d, t=r_c.T @ (t_d - t_c), unit=float(found['unit'].data))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag', type=Path)
    ap.add_argument('--out-prefix', type=Path, default=Path('data/depth_aligned'))
    ap.add_argument('--max-frames', type=int, default=0, help='process only the first N colour frames (0 = all)')
    args = ap.parse_args()
    start = time.perf_counter()
    typestore = get_typestore(Stores.ROS1_NOETIC)
    cal = read_calibration(args.bag, typestore)
    KD, KC, R, t, unit = cal['KD'], cal['KC'], cal['R'], cal['t'], cal['unit']
    print(f'K_depth fx,fy,cx,cy = {KD[0, 0]:.4f} {KD[1, 1]:.4f} {KD[0, 2]:.4f} {KD[1, 2]:.4f}; K_colour = {KC[0, 0]:.4f} {KC[1, 1]:.4f} '
          f'{KC[0, 2]:.4f} {KC[1, 2]:.4f}; t = {np.array2string(t, precision=6)}; depth unit = {unit}')

    # pass 1: stamps and image sizes
    stamps = {COLOR: [], DEPTH: []}
    size = {}
    with Reader(args.bag) as reader:
        conns = [c for c in reader.connections if c.topic in (COLOR, DEPTH)]
        if len(conns) != 2:
            raise RuntimeError('colour or depth image topic missing')
        for conn, _, raw in reader.messages(connections=conns):
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            stamps[conn.topic].append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
            size.setdefault(conn.topic, (msg.height, msg.width))
    cs, ds = np.array(stamps[COLOR]), np.array(stamps[DEPTH])
    if args.max_frames:
        cs = cs[:args.max_frames]
    nearest = np.abs(cs[:, None] - ds[None, :]).argmin(axis=1)
    dts = np.abs(cs - ds[nearest])
    (Hd, Wd), (H, W) = size[DEPTH], size[COLOR]

    # pass 2: depth frames into a disk-backed scratch map (only the ones that are needed)
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out = Path(str(args.out_prefix) + '.npy')
    scratch_path = Path(str(args.out_prefix) + '_depth_scratch.dat')
    last = int(nearest.max()) + 1
    scratch = np.memmap(scratch_path, mode='w+', dtype=np.uint16, shape=(last, Hd, Wd))
    with Reader(args.bag) as reader:
        conn = [c for c in reader.connections if c.topic == DEPTH][0]
        for i, (_, _, raw) in enumerate(reader.messages(connections=[conn])):
            if i >= last:
                break
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            scratch[i] = np.frombuffer(msg.data, dtype='<u2').reshape(Hd, Wd)

    result = np.lib.format.open_memmap(out, mode='w+', dtype=np.uint16, shape=(len(cs), H, W))
    yy, xx = np.indices((Hd, Wd))
    xray, yray = (xx - KD[0, 2]) / KD[0, 0], (yy - KD[1, 2]) / KD[1, 1]
    for fi, di in enumerate(nearest):
        d = scratch[di].astype(np.float32) * unit                         # metres
        valid = d > 0
        points = np.stack((xray[valid] * d[valid], yray[valid] * d[valid], d[valid]), axis=0)
        pc = R @ points + t[:, None]                                      # p_c = R_c^T (R_d p_d + t_d - t_c)
        u = np.rint(KC[0, 0] * pc[0] / pc[2] + KC[0, 2]).astype(np.int32)
        v = np.rint(KC[1, 1] * pc[1] / pc[2] + KC[1, 2]).astype(np.int32)
        ok = (pc[2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ids = v[ok] * W + u[ok]
        order = np.lexsort((pc[2, ok], ids))                              # minimum z per colour pixel
        ids, zs = ids[order], pc[2, ok][order]
        first = np.r_[True, ids[1:] != ids[:-1]]
        frame = np.zeros(H * W, dtype=np.uint16)
        frame[ids[first]] = np.clip(np.rint(zs[first] * 1000), 1, 65535).astype(np.uint16)
        frame = frame.reshape(H, W)
        validmask = (frame > 0).astype(np.uint8)
        count = cv2.filter2D(validmask, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - validmask
        med = cv2.medianBlur(frame, 3)
        fill = (frame == 0) & (count >= 5)
        frame[fill] = med[fill]
        result[fi] = frame
    result.flush()
    np.save(str(args.out_prefix) + '_stamps.npy', cs)
    print(f'frames={len(cs)} depth_frames={len(ds)} valid_fraction={float(np.mean(result > 0)):.4f} '
          f'max_nearest_dt={dts.max():.6f}s runtime={time.perf_counter() - start:.1f}s')
    del scratch
    scratch_path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
