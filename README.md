# CollaborICE: real-time SMPL-X from RGB-D

RGB-D camera (RealSense) -> Multi-HMR + depth refinement + WiLoR hands -> `/human_smplx` (SMPL-X) at ~30 Hz.

## Setup from scratch (RealSense + SMPL-X)

Target: a new machine with Ubuntu 24.04, ROS 2 Jazzy, an NVIDIA GPU (CUDA) and a RealSense D4xx (USB 3 port and cable).

```bash
# 1. NVIDIA driver (then reboot)
sudo ubuntu-drivers install && sudo reboot
nvidia-smi                                   # must list the GPU

# 2. ROS 2 Jazzy: https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html (ros-jazzy-desktop)

# 3. RealSense driver + ROS wrapper + build tools
sudo apt install git wget python3-virtualenv python3-colcon-common-extensions \
     ros-jazzy-cv-bridge ros-jazzy-realsense2-camera
sudo wget -O /etc/udev/rules.d/99-realsense-libusb.rules \
     https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules
sudo udevadm control --reload-rules && sudo udevadm trigger      # then replug the camera

# 4. clone + Python env
source /opt/ros/jazzy/setup.bash
git clone https://github.com/PARCO-LAB/collaborice_ws.git ~/collaborice_ws
cd ~/collaborice_ws
python3 -m virtualenv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"    # must print True

# 5. models (cloned inside the package, gitignored)
cd src/human_smplx_estimator/human_smplx_estimator
git clone https://github.com/naver/multi-hmr.git multihmr
git clone https://github.com/rolpotamias/WiLoR.git wilor
mkdir -p wilor/mano_data
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt -P wilor/pretrained_models/

# 6. build (NOT with --symlink-install, it bypasses the venv)
cd ~/collaborice_ws
colcon build --packages-select custom_msg human_smplx_estimator smplx_viewer
```

Check the camera before going on: `ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true`, then `ros2 topic hz /camera/camera/color/image_raw`.

Files to download by hand (free licence, non-commercial):

| File | From | Put in (`src/human_smplx_estimator/human_smplx_estimator/`) |
|---|---|---|
| `SMPLX_NEUTRAL.npz` | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) | `multihmr/models/smplx/` |
| `smpl_mean_params.npz` | URL in `multihmr/demo.py` | `multihmr/models/` |
| `MANO_RIGHT.pkl` | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) | `wilor/mano_data/` |

The Multi-HMR checkpoint is downloaded automatically on the first run. Without `wilor/` the node runs with hands disabled.

## Run

Each terminal needs:
```bash
source /opt/ros/jazzy/setup.bash
source ~/collaborice_ws/.venv/bin/activate
source ~/collaborice_ws/install/setup.bash
```

```bash
# terminal 1: camera (depth aligned to colour is required)
ros2 launch realsense2_camera rs_launch.py depth_module.depth_profile:=1280x720x30 pointcloud.enable:=false align_depth.enable:=true

# terminal 2: SMPL-X
ros2 run human_smplx_estimator smplx_realtime

# terminal 3: check
ros2 topic hz /human_smplx

# terminal 4 (optional): 3D view of the SMPL-X meshes
ros2 run smplx_viewer smplx_viewer
```

- Inputs: `/camera/camera/color/image_raw`, `/camera/camera/color/camera_info`, `/camera/camera/aligned_depth_to_color/image_raw`
  (override with `-p rgb_topic:=... -p info_topic:=... -p depth_topic:=...`).
- Outputs: `/human_smplx` (`custom_msg/SmplxArray`), `/human_poses_smplx` (COCO `SkeletonArray`).
- Options (`--ros-args -p name:=value`): `use_depth:=false` (RGB only, less accurate), `use_hands:=false` (faster), `max_hz`, `hands_hz`, `model_name`.

Record an AMASS-style `.npz` (stop with Ctrl+C):
```bash
ros2 run human_smplx_estimator smplx_recorder --ros-args -p output:=~/recordings/test_stageii.npz
```

## Topics and messages

All coordinates are in the camera frame (`frame_id: camera`), metres; rotations are axis-angle (rad).
Message definitions: `src/custom_msg/msg/`. Inspect with `ros2 topic echo /human_smplx --once`.

**`/human_smplx`** (`custom_msg/SmplxArray`): `header` + `persons[]`, one `SmplxPerson` per tracked person.

| Field | Type / size | Meaning |
|---|---|---|
| `person_id` | uint32 | stable id (tracked across frames) |
| `score` | float32 | detection confidence |
| `betas` | float32[10] | body shape |
| `global_orient` | float32[3] | root orientation |
| `body_pose` | float32[63] | 21 body joints |
| `left_hand_pose`, `right_hand_pose` | float32[45] each | 15 finger joints per hand (WiLoR; rest pose if `use_hands:=false`) |
| `jaw_pose`, `expression` | float32[3], float32[10] | face (not refined: do not rely on them) |
| `transl` | float32[3] | pelvis position |
| `joints` | Point[127] | 3D SMPL-X joints, SMPL-X order (index 0 = pelvis) |

**`/human_poses_smplx`** (`custom_msg/SkeletonArray`): `header` + `skeletons[]`, one `Skeleton` per person, same format as `/human_poses` of the YOLO pipeline.

| Field | Type | Meaning |
|---|---|---|
| `person_id` | uint32 | same id as in `/human_smplx` |
| `keypoints` | Pose[14] | 3D position (`orientation.w = 1`, unused) |
| `keypoint_names` | string[14] | `LEye, REye, LShoulder, RShoulder, LElbow, RElbow, LWrist, RWrist, LHip, RHip, LKnee, RKnee, LAnkle, RAnkle` (same order as `keypoints`) |

## Viewer

`smplx_viewer` opens a raylib window (COMETH-viewer `SceneSMPL`, deferred shading + shadows) with the SMPL-X meshes
of the newest `/human_smplx` message. Needs a display; `raylib` comes from `requirements.txt`.

```bash
ros2 run smplx_viewer smplx_viewer
ros2 run smplx_viewer smplx_viewer --ros-args -p depth_topic:='' -p camera_tilt_deg:=15.0   # no depth: give the camera pitch
```

- Camera: Ctrl + left drag orbit, Ctrl + right drag pan, wheel zoom, Esc closes. The default view looks from the RGB-D camera.
- Multi-person: every message is the full set of people. One mesh per person, coloured by `person_id` (8 colours),
  at most `max_persons`. A person missing from a message disappears immediately; everybody is hidden after
  `timeout` s without messages.
- Floor: one plane, common to all the people, fitted on the aligned depth image of the RealSense (robust RANSAC,
  refitted every `floor_period` s and smoothed; the log prints the camera height and pitch it found). Without depth
  it is levelled with `camera_tilt_deg`.
- Floor contact (`ground_contact`, on by default): every person is moved vertically so that the lower of the two feet
  touches the common floor; the other foot can be lifted, no foot goes through the floor. Only the display changes,
  not the messages. With `ground_contact:=false` all the people keep their estimated height and the floor is the
  depth plane, `camera_height` m below the camera, or the lowest vertex of all people (smoothed).
  With `follow` the orbit centre is the mean pelvis of the people.
- Speed: all the people of a message are posed by one batched SMPL-X forward on the GPU, about 5 ms per message
  for 1 to 8 people on the RTX 4090 (about 25 ms for 8 with `device:=cpu`). Only the newest message is drawn,
  so a slow viewer skips messages instead of lagging. Timings are logged every `stats_period` s.

| Option | Default | Meaning |
|---|---|---|
| `topic` | `/human_smplx` | `SmplxArray` topic |
| `smplx_model` | Multi-HMR `SMPLX_NEUTRAL.npz` | SMPL-X model file |
| `device` | `cuda` | SMPL-X forward (`cpu` is used if CUDA is not available) |
| `ground_contact` | `true` | lower foot of every person on the floor |
| `depth_topic`, `camera_info_topic` | `/camera/camera/aligned_depth_to_color/image_raw`, `/camera/camera/color/camera_info` | floor plane from depth (`depth_topic:=''` = off) |
| `floor_period` | `1.0` | s between floor fits |
| `camera_tilt_deg` | `0.0` | camera pitch, > 0 looking down: levels the floor without depth |
| `camera_height` | `0.0` | only with `ground_contact:=false` and no depth: camera height in m, `0` = lowest vertex |
| `floor_alpha` | `0.05` | smoothing of that lowest-vertex floor (EMA weight of the new frame) |
| `min_score`, `max_persons`, `timeout` | `0.0`, `8`, `1.0` | people filter, max shown, s before hiding |
| `follow` | `true` | orbit centre follows the people |
| `camera_distance`, `camera_azimuth`, `camera_altitude` | `4.0`, `0.0`, `0.3` | initial orbit camera |
| `width`, `height`, `fps` | `1280`, `720`, `30` | window |
| `fullscreen` | `false` | start in borderless full screen; at runtime **F11** or **Alt+Enter** toggle it and **ESC** leaves it (ESC closes the viewer when windowed). Disabled while `record_video` is on |
| `show_info`, `stats_period` | `true`, `10.0` | on-screen rate/people, s between timing logs (`0` = off) |
| `record_video`, `video_path` | `false`, `smplx_viewer.mp4` | save the window as mp4 |

## Other nodes

- `smplx_offline`: max precision, whole-sequence refinement, writes `.npz` on Ctrl+C or `idle_timeout`:
  `ros2 run human_smplx_estimator smplx_offline --ros-args -p output:=~/recordings/run1.npz -p idle_timeout:=15.0`
- `human_pose_estimator` (YOLOv8) -> `human_motion_refiner` (tracking + FLK): `ros2 run human_pose_estimator human_pose_estimator`,
  then `ros2 run human_motion_refiner human_motion_refiner --ros-args -p use_input_ids:=false` (YOLO ids are per-frame
  indices, so the refiner must track). The refiner needs FLK cloned into
  `src/human_motion_refiner/human_motion_refiner/FLK` ([PARCO-LAB/FLK](https://github.com/PARCO-LAB/FLK), follow its instructions).
  On the SMPL-X output (keeps the stable ids of `smplx_realtime`):
  `ros2 run human_motion_refiner human_motion_refiner --ros-args -r /human_poses:=/human_poses_smplx`.
  Options: `use_input_ids` (default `true`; `false` = track with Hungarian matching, needed for YOLO), `max_match_dist` (m, `0.5`),
  `max_lost_frames` (`30`, a person who comes back within this keeps the id), `max_predict_frames` (`10`, missing people
  are predicted by FLK for this many frames), `max_distance` (m, `3.0`, farther people are dropped).
- `tools/bag_feeder.py`: replay a recorded bag into the camera topics (see its docstring).

Do not run `smplx_realtime`, `smplx_offline` and `human_smplx_estimator` at the same time (same topics).

## Troubleshooting

- `No module named torch/rclpy`: venv not active, created without `--system-site-packages`, or built with `--symlink-install`.
- `torch.cuda.is_available()` is `False`: check `nvidia-smi` and the torch wheel.
- No output: check the three input topics with `ros2 topic hz`; depth must be aligned to colour.
- `hands disabled` warning: `wilor/`, `wilor_final.ckpt` or `MANO_RIGHT.pkl` missing.
- Viewer does not open: it needs a display (`DISPLAY` set; over ssh use `ssh -X` or a virtual display such as `xvfb-run`,
  which renders in software and is slow). `SMPL-X on cpu` in its log: CUDA is not visible to the venv.
- Viewer slows down `smplx_realtime` (same GPU): run it with `-p device:=cpu`.
- Stop a node with `kill -9` on the python process (the `ros2 run` wrapper survives); never use `pkill -f` with a pattern matching your own command.
