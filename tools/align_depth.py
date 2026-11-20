#!/usr/bin/env python3
"""Align RealSense ROS1 bag depth frames into the color camera."""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

COLOR = '/device_0/sensor_1/Color_0/image/data'
DEPTH = '/device_0/sensor_0/Depth_0/image/data'
KD = np.array([[595.0079, 0, 411.5284], [0, 595.0079, 247.1151], [0, 0, 1.]])
KC = np.array([[611.0980, 0, 431.4244], [0, 610.0275, 247.8771], [0, 0, 1.]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag', type=Path)
    ap.add_argument('--out-prefix', type=Path, default=Path('data/h0t0_depth_aligned'))
    args = ap.parse_args()
    start = time.perf_counter()
    typestore = get_typestore(Stores.ROS1_NOETIC)
    # Two streaming passes: timestamps first, then decoded depth frames to a disk-backed scratch map.
    with Reader(args.bag) as reader:
        conns = {c.topic: c for c in reader.connections if c.topic in (COLOR, DEPTH)}
        stamps = {COLOR: [], DEPTH: []}
        for conn, _, raw in reader.messages(connections=list(conns.values())):
            if conn.topic in stamps:
                msg = typestore.deserialize_ros1(raw, conn.msgtype)
                stamps[conn.topic].append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
    cs, ds = np.array(stamps[COLOR]), np.array(stamps[DEPTH])
    nearest = np.abs(cs[:, None] - ds[None, :]).argmin(axis=1)
    dts = np.abs(cs - ds[nearest])
    H, W = 480, 848
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    out = Path(str(args.out_prefix) + '.npy')
    stampout = Path(str(args.out_prefix) + '_stamps.npy')
    scratch_path = Path(str(args.out_prefix) + '_depth_scratch.dat')
    scratch = np.memmap(scratch_path, mode='w+', dtype=np.uint16, shape=(len(ds), H, W))
    with Reader(args.bag) as reader:
        conns = {c.topic: c for c in reader.connections if c.topic == DEPTH}
        i = 0
        for conn, _, raw in reader.messages(connections=list(conns.values())):
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            scratch[i] = np.frombuffer(msg.data, dtype='<u2').reshape(H, W)
            i += 1
    if i != len(ds):
        raise RuntimeError(f'depth count mismatch: {i} != {len(ds)}')
    result = np.lib.format.open_memmap(out, mode='w+', dtype=np.uint16, shape=(len(cs), H, W))
    yy, xx = np.indices((H, W))
    xray, yray = (xx-KD[0,2])/KD[0,0], (yy-KD[1,2])/KD[1,1]
    # Quaternion is sign-flipped to w positive; R is color-to-depth. p_c=R.T@(p_d-t).
    q = np.array([0.000696, -0.000867, 0.000353, 0.9999993]) # x,y,z,w
    x,y,z,w=q
    R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    t=np.array([0.015090,0.,-0.0000590])
    for fi, di in enumerate(nearest):
        d=scratch[di].astype(np.float32)*.001
        valid=d>0
        points=np.stack((xray[valid]*d[valid],yray[valid]*d[valid],d[valid]),axis=0)
        pc=R.T@(points-t[:,None])
        u=np.rint(KC[0,0]*pc[0]/pc[2]+KC[0,2]).astype(np.int32)
        v=np.rint(KC[1,1]*pc[1]/pc[2]+KC[1,2]).astype(np.int32)
        ok=(pc[2]>0)&(u>=0)&(u<W)&(v>=0)&(v<H)
        ids=v[ok]*W+u[ok]
        # lexsort selects minimum z per projected color pixel.
        order=np.lexsort((pc[2,ok],ids)); ids=ids[order]; zs=pc[2,ok][order]
        first=np.r_[True,ids[1:]!=ids[:-1]]
        frame=np.zeros(H*W,dtype=np.uint16)
        frame[ids[first]]=np.clip(np.rint(zs[first]*1000),1,65535).astype(np.uint16)
        frame=frame.reshape(H,W)
        # Fill only isolated holes with >=5 valid neighbours; median ignores invalid samples.
        validmask=(frame>0).astype(np.uint8)
        count=cv2.filter2D(validmask,-1,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-validmask
        med=cv2.medianBlur(frame,3)
        fill=(frame==0)&(count>=5)
        frame[fill]=med[fill]
        result[fi]=frame
        if fi==800:
            # Colored edge overlay; obtain corresponding color image in streamed pass below.
            check_depth=frame.copy()
    result.flush()
    np.save(stampout,cs)
    # Extract the color frame for the depth-edge alignment visual check.
    with Reader(args.bag) as reader:
        conns={c.topic:c for c in reader.connections if c.topic==COLOR}
        j=0
        for conn,_,raw in reader.messages(connections=list(conns.values())):
            msg=typestore.deserialize_ros1(raw,conn.msgtype)
            if j==800:
                color=np.frombuffer(msg.data,dtype=np.uint8).reshape(H,W,3)
                break
            j+=1
    edges=cv2.Canny(check_depth.astype(np.uint8),40,100)>0
    overlay=color.copy(); overlay[edges]=[255,0,0]
    cv2.imwrite(str(args.out_prefix.parent/'depth_align_check.png'),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
    valid_frac=float(np.mean(result>0))
    centre=result[800,210:270,390:450]; vals=centre[centre>0]
    print(f'frames={len(cs)} depth_frames={len(ds)} valid_fraction={valid_frac:.4f} max_nearest_dt={dts.max():.6f}s runtime={time.perf_counter()-start:.1f}s')
    print(f'frame800 centre depth median={np.median(vals)/1000 if vals.size else float("nan"):.3f}m')
    del scratch
    scratch_path.unlink(missing_ok=True)

if __name__ == '__main__':
    main()
