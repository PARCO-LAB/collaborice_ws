# CollaborICE motion refiner workspace

## Quick start: real-time SMPL-X from an RGB-D stream
Step-by-step guide to set up a fresh machine and run `smplx_realtime` (RGB-D camera -> Multi-HMR + depth refinement + WiLoR hands -> `/human_smplx`).
The detailed description of every node and parameter is in the sections below.

### 0. Requirements
- Ubuntu with ROS 2 (tested: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12) and an NVIDIA GPU with a recent driver. **CUDA is mandatory**: the nodes
  use `torch.device('cuda')`. Tested on an RTX 4090 (about 24 ms/frame, 30 Hz); a slower GPU just drops frames.
- An RGB-D camera that publishes colour, `camera_info` and depth aligned to colour (RealSense D4xx).
- Accounts and licences (free, non-commercial) for the SMPL-X and MANO models, see steps 2 and 3.
- System packages:
```
sudo apt install git wget python3-virtualenv python3-colcon-common-extensions \
     ros-$ROS_DISTRO-cv-bridge ros-$ROS_DISTRO-realsense2-camera ros-$ROS_DISTRO-rviz2
```
(`ros-$ROS_DISTRO-realsense2-camera` is the apt build of the RealSense ROS wrapper; alternatively build it from
[realsense-ros](https://github.com/IntelRealSense/realsense-ros).)

### 1. Clone and Python environment
```
source /opt/ros/$ROS_DISTRO/setup.bash
cd ~
git clone https://github.com/PARCO-LAB/collaborice_ws.git
cd collaborice_ws
python3 -m virtualenv --system-site-packages .venv    # --system-site-packages keeps rclpy / cv_bridge visible
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```
`requirements.txt` pins torch 2.7.0 (default CUDA 12.6 wheels from PyPI), numpy 1.26.4 and opencv-python 4.11.0.86: do not upgrade them
(`pip install mediapipe` can change numpy/opencv, see the optional step below).

### 2. Multi-HMR (body)
```
cd src/human_smplx_estimator/human_smplx_estimator
git clone https://github.com/naver/multi-hmr.git multihmr
```
- Register at [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de), download `SMPLX_NEUTRAL.npz` and put it in `multihmr/models/smplx/`.
- Download `smpl_mean_params.npz` into `multihmr/models/` (the URL is in `multihmr/demo.py`).
- The checkpoint (`multiHMR_672_S` for real time) is downloaded automatically into `multihmr/models/multiHMR/` on the first run.

### 3. WiLoR (fingers and wrist)
```
git clone https://github.com/rolpotamias/WiLoR.git wilor
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt -P wilor/pretrained_models/
mkdir -p wilor/mano_data
```
Register at [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de), download MANO and copy `MANO_RIGHT.pkl` into `wilor/mano_data/`.
The WiLoR hand detector is not needed. Without the `wilor` folder the nodes start with `use_hands` disabled (a warning is logged).

Expected layout (the folders `multihmr/` and `wilor/` are gitignored, so they must be recreated on every machine):
```
src/human_smplx_estimator/human_smplx_estimator/
|-- multihmr/models/smplx/SMPLX_NEUTRAL.npz
|-- multihmr/models/smpl_mean_params.npz
`-- wilor/
    |-- mano_data/MANO_RIGHT.pkl
    `-- pretrained_models/wilor_final.ckpt
```

### 4. Build
```
cd ~/collaborice_ws
colcon build --packages-select custom_msg human_smplx_estimator
source install/setup.bash
```
Build **without** `--symlink-install` (it writes a `#!/usr/bin/python3` shebang that bypasses the venv, so torch is not found) and rebuild after every
code change. Optional sanity check: `python -m pytest src/human_smplx_estimator/test/test_core.py`.

### 5. Run
Every terminal needs ROS, the venv and the workspace:
```
source /opt/ros/$ROS_DISTRO/setup.bash
source ~/collaborice_ws/.venv/bin/activate
source ~/collaborice_ws/install/setup.bash
```
Terminal 1 - camera (`align_depth.enable:=true` is required):
```
ros2 launch realsense2_camera rs_launch.py depth_module.depth_profile:=1280x720x30 pointcloud.enable:=false align_depth.enable:=true
```
Terminal 2 - real-time SMPL-X:
```
ros2 run human_smplx_estimator smplx_realtime
```
Terminal 3 - check the output:
```
ros2 topic hz /human_smplx
ros2 topic echo /human_smplx --once
```
Inputs (RealSense defaults, override with `rgb_topic`, `info_topic`, `depth_topic`): `/camera/camera/color/image_raw`,
`/camera/camera/color/camera_info`, `/camera/camera/aligned_depth_to_color/image_raw`.
Outputs: `/human_smplx` (`custom_msg/SmplxArray`) and `/human_poses_smplx` (COCO-style `SkeletonArray`).

Useful options (`--ros-args -p name:=value`): `use_depth:=false` (RGB only, much less accurate in depth), `use_hands:=false` (frees GPU, fewer dropped frames),
`max_hz`, `hands_hz`, `model_name`. The node logs fps in/out, dropped frames and per-stage times every `stats_period` seconds.

To record the output to an AMASS-style `.npz` run `smplx_recorder` (see below).

### 6. Troubleshooting
- `No module named torch` / `rclpy`: the venv is not active, the venv was created without `--system-site-packages`, or the package was built with `--symlink-install`.
- `CUDA` errors / `torch.cuda.is_available()` is `False`: check the NVIDIA driver (`nvidia-smi`) and that the torch wheel matches it.
- The node starts but never publishes: check that all three input topics exist and carry data (`ros2 topic hz ...`) and that depth is aligned to colour. With `use_depth:=false` the depth topic is not needed.
- `hands disabled` warning: the `wilor` folder, `wilor_final.ckpt` or `MANO_RIGHT.pkl` is missing.
- Multi-HMR cannot find `SMPLX_NEUTRAL.npz`: it must be in `multihmr/models/smplx/` (the node `chdir`s into `multihmr/`).
- Do not run `smplx_realtime`, `smplx_offline` and `human_smplx_estimator` together: they use the same topics.
- To stop a node, `kill -9` the python process (the `ros2 run` wrapper survives). Do not use `pkill -f` with a pattern that matches your own command line.

## Installation (all packages)
The Quick start above covers the SMPL-X pipeline only. For the whole workspace (YOLOv8 pose estimator and the FLK refiner too), in the home directory:
```
git clone https://github.com/PARCO-LAB/collaborice_ws.git
cd collaborice_ws
python3 -m virtualenv --system-site-packages .venv
source .venv/bin/activate
```

Install realsense ros2 wrapper from [here](https://github.com/IntelRealSense/realsense-ros).


Install additional requirements:
```
pip install -r requirements.txt
```

### Human Motion Refiner
In the home directory:
```
cd src/human_motion_refiner/human_motion_refiner
git clone https://github.com/PARCO-LAB/FLK.git
```
And then follow the instruction of the [FLK page](https://github.com/PARCO-LAB/FLK)


### Human SMPL-X Estimator (Multi-HMR)
In the home directory:
```
cd src/human_smplx_estimator/human_smplx_estimator
git clone https://github.com/naver/multi-hmr.git multihmr
```
Download `SMPLX_NEUTRAL.npz` from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) (licence required) and place it in `multihmr/models/smplx/`. Download `smpl_mean_params.npz` into `multihmr/models/` (URL in `multihmr/demo.py`). The node downloads the checkpoint (e.g. `multiHMR_896_L`, or the lighter `multiHMR_672_S`) into `multihmr/models/multiHMR/` on first run. Multi-HMR is licensed CC BY-NC-SA 4.0.

### Hands: WiLoR (fingers and wrist)
Multi-HMR does not estimate the fingers (its hand output is essentially the mean pose), so the real-time and offline nodes take
fingers and wrist orientation from [WiLoR](https://github.com/rolpotamias/WiLoR) (MANO, converted to SMPL-X). In the same folder as Multi-HMR:
```
cd src/human_smplx_estimator/human_smplx_estimator
git clone https://github.com/rolpotamias/WiLoR.git wilor
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt -P wilor/pretrained_models/
```
Download MANO from [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) (licence required) and copy `MANO_RIGHT.pkl` into `wilor/mano_data/`. The WiLoR hand detector
(`detector.pt`) is not needed: hand crops come from the projected SMPL-X hand joints. WiLoR models are CC-BY-NC-ND, MANO is non-commercial.
If the folder is missing the nodes start with `use_hands` disabled (a warning is logged).

Optional offline refinement of the fingers with MediaPipe 2D landmarks (`hands_refine`): `pip install mediapipe` (it may change numpy/opencv: keep numpy 1.26.x and opencv-python 4.11.0.86 as in `requirements.txt`) and
```
wget https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task -P src/human_smplx_estimator/human_smplx_estimator/wilor/pretrained_models/
```

## Usage
### RGB-D Camera node
In case of a single camera setup, run:
```
ros2 launch realsense2_camera rs_launch.py depth_module.depth_profile:=1280x720x30 pointcloud.enable:=false align_depth.enable:=true
```

In case of a multi-camera setup, launch for each camera:
```
ros2 launch realsense2_camera rs_launch_get_params_from_yaml.py camera_name:=d455f config_file:="/home/realsense/ros2_ws/data/rs_d455_45deg.yaml"
ros2 launch realsense2_camera rs_launch_get_params_from_yaml.py camera_name:=d435 config_file:="/home/realsense/ros2_ws/data/rs_d435.yaml"
```

### 3D Human Pose Estimation node
In the ws folder:
```
colcon build
```

Run:
```
ros2 run human_pose_estimator human_pose_estimator
```

### 3D SMPL-X Estimation nodes (Multi-HMR)
Run from the project venv with the workspace sourced (`colcon build` **without** `--symlink-install`). Besides the RGB image and
`camera_info`, the two refined nodes use the depth image aligned to colour (`/camera/camera/aligned_depth_to_color/image_raw`,
i.e. RealSense `align_depth.enable:=true`); with `-p use_depth:=false` they run on RGB only (much less accurate in depth).

**Real-time** (`smplx_realtime`, target 30 Hz, drops frames when late): Multi-HMR `multiHMR_672_S` -> pelvis tracking (stable
person ids) -> depth correction of shoulder/elbow/wrist (causal median, closed-form IK) -> One Euro filter -> `/human_smplx`
(`custom_msg/SmplxArray`) and `/human_poses_smplx` (COCO-style `SkeletonArray`). Only the newest synchronised frame is kept; the node logs
fps in/out, dropped frames and per-stage times every `stats_period` seconds.
```
ros2 run human_smplx_estimator smplx_realtime
```
Parameters: `model_name` (`multiHMR_672_S`), `max_hz` (30), `use_depth`, `median_window` (5), `w_shoulder/w_elbow/w_wrist` (0.5/0.8/0.8),
`one_euro_min_cutoff` (1.5) and `one_euro_beta` (10), `betas_alpha` (shape EMA), `det_thresh`, topic names.

**Offline** (`smplx_offline`, no frame loss, maximum precision): `multiHMR_896_L`; every frame that reaches the node is queued and
processed in order, then at the end each tracked person is refined as a whole sequence (median betas, centred median of the depth
corrections, batched IK with temporal smoothness, zero-phase low-pass) and saved as an AMASS-style `.npz` (plus `_stamps.npy` and the
unrefined `_raw.npz`; one `_id<N>` file per person if several are tracked). It finishes on Ctrl+C or `idle_timeout` seconds after the
last frame. Use a replay rate the middleware can deliver (`queue_depth` frames are buffered); detected timestamp gaps are reported.
```
ros2 run human_smplx_estimator smplx_offline --ros-args -p output:=~/recordings/run1.npz -p idle_timeout:=15.0
```
Parameters: `model_name` (`multiHMR_896_L`), `output`, `idle_timeout` (0 = off), `queue_depth` (2000), `lowpass_hz` (8, 0 = off),
`median_window` (9), `ik_iters` (300), `hold_on_miss`, `min_track_frames`, `save_raw`, `use_depth`.

Hands (both nodes): `use_hands` (true), `wrist_max_deg` (110: a wrist estimate bending more than this from the forearm is discarded). Real-time: `hands_hz` (10) and `hands_fp16` (true);
WiLoR runs in its own thread at that rate on the newest frame, and the last wrist (relative to the forearm) and finger result is applied to every frame (about 25 ms per update for two hands in fp16; at 10 Hz
it costs about 1 fps and a few more dropped frames when sharing the GPU). Offline: WiLoR runs on every frame in fp32 (`hands_fp16`), the wrists are set after the arm refinement, missing estimates hold the nearest valid frame.
Offline only: `hands_refine` (true when mediapipe is installed) runs MediaPipe Hands on every frame (CPU, about 30 ms) and, at the end, refines fingers and wrists of the whole sequence by
fitting their 2D landmarks with the WiLoR pose as a prior (`hands_fit_sigma_f`, 0.25 rad; smaller stays closer to WiLoR), then low-passes again. The real-time node does not use it.
The offline node also writes `<output>_records.pkl` with the per-frame data, so a failed refinement does not lose the run.

Plain node without depth/tracking/filtering (the original one): `ros2 run human_smplx_estimator human_smplx_estimator`.
Depth-corrected recordings can also be post-processed with `tools/refine_arms_depth.py` and `tools/smooth_smplx.py`.

### Record an AMASS-style .npz
Records the subject seen on `/human_smplx` into a SMPL-X `.npz` with the same keys as AMASS `*_stageii.npz` (`poses` 165-D, `trans`, 16 `betas`, `mocap_frame_rate`, ... ; Z-up frame, no mocap marker fields). Stop with Ctrl+C to save:
```
ros2 run human_smplx_estimator smplx_recorder --ros-args -p output:=~/recordings/test_stageii.npz
```
Parameters: `topic`, `output`, `save_stamps` (sidecar `_stamps.npy`), `gender`, `fps` (0 = from message stamps), `min_score`, `hold_on_miss`, `camera_to_amass` (set false to keep the camera frame).

### Replay a recorded bag
`tools/bag_feeder.py` replays the colour stream of a librealsense ROS 1 `.bag` into the ROS 2 camera topics (see its docstring):
```
python tools/bag_feeder.py ~/nas/INDE/LAM/raw/rosbag/h0t0.bag --max-frames 200 --rate 15 --record-dir out
```
Options: `--aligned-depth depth.npy` also publishes the aligned depth (build it with `tools/align_depth.py`), `--stride 2` turns the 60 fps bag
into 30 Hz, `--preload` builds all messages in memory first so that the exact rate is kept (use it to test real-time rates). Copy the
bag to local disk first: the NAS is slow.

### COMETH node

In the ws folder:
```
ros2 run human_motion_refiner human_motion_refiner
```

### Visualization
To visualize the pipeline:
```
ros2 run rviz2 rviz2
```
