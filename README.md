# CollaborICE: real-time SMPL-X from RGB-D

RGB-D camera (RealSense) -> Multi-HMR + depth refinement + WiLoR hands -> `/human_smplx` (SMPL-X) at ~30 Hz.

Requirements: Ubuntu + ROS 2 (tested on 24.04 / Jazzy), NVIDIA GPU with CUDA (tested on RTX 4090), RealSense D4xx.

## Install

```bash
# 1. system packages
sudo apt install git wget python3-virtualenv python3-colcon-common-extensions \
     ros-$ROS_DISTRO-cv-bridge ros-$ROS_DISTRO-realsense2-camera

# 2. clone + Python env
source /opt/ros/$ROS_DISTRO/setup.bash
git clone https://github.com/PARCO-LAB/collaborice_ws.git ~/collaborice_ws
cd ~/collaborice_ws
python3 -m virtualenv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"    # must print True

# 3. models (cloned inside the package, gitignored)
cd src/human_smplx_estimator/human_smplx_estimator
git clone https://github.com/naver/multi-hmr.git multihmr
git clone https://github.com/rolpotamias/WiLoR.git wilor
mkdir -p wilor/mano_data
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt -P wilor/pretrained_models/

# 4. build (NOT with --symlink-install, it bypasses the venv)
cd ~/collaborice_ws
colcon build --packages-select custom_msg human_smplx_estimator
```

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
source /opt/ros/$ROS_DISTRO/setup.bash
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
```

- Inputs: `/camera/camera/color/image_raw`, `/camera/camera/color/camera_info`, `/camera/camera/aligned_depth_to_color/image_raw`
  (override with `-p rgb_topic:=... -p info_topic:=... -p depth_topic:=...`).
- Outputs: `/human_smplx` (`custom_msg/SmplxArray`), `/human_poses_smplx` (COCO `SkeletonArray`).
- Options (`--ros-args -p name:=value`): `use_depth:=false` (RGB only, less accurate), `use_hands:=false` (faster), `max_hz`, `hands_hz`, `model_name`.

Record an AMASS-style `.npz` (stop with Ctrl+C):
```bash
ros2 run human_smplx_estimator smplx_recorder --ros-args -p output:=~/recordings/test_stageii.npz
```

## Other nodes

- `smplx_offline`: max precision, whole-sequence refinement, writes `.npz` on Ctrl+C or `idle_timeout`:
  `ros2 run human_smplx_estimator smplx_offline --ros-args -p output:=~/recordings/run1.npz -p idle_timeout:=15.0`
- `human_pose_estimator` (YOLOv8) -> `human_motion_refiner` (tracking + FLK): `ros2 run human_pose_estimator human_pose_estimator`,
  then `ros2 run human_motion_refiner human_motion_refiner`. The refiner needs FLK cloned into
  `src/human_motion_refiner/human_motion_refiner/FLK` ([PARCO-LAB/FLK](https://github.com/PARCO-LAB/FLK), follow its instructions).
- `tools/bag_feeder.py`: replay a recorded bag into the camera topics (see its docstring).

Do not run `smplx_realtime`, `smplx_offline` and `human_smplx_estimator` at the same time (same topics).

## Troubleshooting

- `No module named torch/rclpy`: venv not active, created without `--system-site-packages`, or built with `--symlink-install`.
- `torch.cuda.is_available()` is `False`: check `nvidia-smi` and the torch wheel.
- No output: check the three input topics with `ros2 topic hz`; depth must be aligned to colour.
- `hands disabled` warning: `wilor/`, `wilor_final.ckpt` or `MANO_RIGHT.pkl` missing.
- Stop a node with `kill -9` on the python process (the `ros2 run` wrapper survives); never use `pkill -f` with a pattern matching your own command.
