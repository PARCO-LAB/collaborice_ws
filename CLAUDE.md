# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ROS 2 workspace (`src/` holds colcon packages) for a real-time multi-person 3D human pose pipeline: RGB-D camera (RealSense) → YOLOv8 2D pose lifted to 3D via depth → tracking + temporal filtering with FLK (COMETH) → RViz. There is no top-level build script; everything is driven through `colcon` and `ros2 run`.

## Setup and commands

Source ROS 2 first, then use a virtualenv (README uses `.venv`) for the Python deps in `requirements.txt` (torch, ultralytics, opencv, numpy pinned). The RealSense ROS wrapper (`realsense2_camera`) is installed separately.

```
colcon build                                   # from workspace root; builds all three packages
colcon build --packages-select human_motion_refiner   # single package
source install/setup.bash

ros2 run human_pose_estimator human_pose_estimator    # YOLO + depth → /human_poses
ros2 run human_motion_refiner human_motion_refiner    # tracking + FLK → /human_poses_refined
ros2 run rviz2 rviz2                                  # visualize /visualization_skeletons
```

Camera launch commands (single and multi-camera) are in `README.md`. The pipeline expects RealSense topics under `/camera/camera/...` (color image, `aligned_depth_to_color`, `camera_info`), so launch with `align_depth.enable:=true`.

Tests are the stock ament lint tests (`test_copyright`, `test_flake8`, `test_pep257`) in each package's `test/`; there are no functional tests. Run with `colcon test --packages-select <pkg>` or a single one via `python -m pytest src/<pkg>/test/test_flake8.py`. Note the existing code does not follow flake8/pep257 and the package.xml licence fields are still `TODO`, so these tests are expected to fail today.

## Architecture

Packages, connected by ROS topics:

- **`custom_msg`** (ament_cmake): `Skeleton` (header, `person_id`, `geometry_msgs/Pose[] keypoints`, parallel `string[] keypoint_names`) and `SkeletonArray`. Keypoints are sent as a sparse list with names, so missing/low-confidence joints are simply absent. Both Python packages depend on it, so it must be built before them.
- **`human_pose_estimator`**: subscribes (via `message_filters.TimeSynchronizer`, exact-timestamp sync) to RGB, aligned depth and camera info; runs `yolov8n-pose.pt` (the `.pt` weights are gitignored/auto-downloaded by ultralytics); back-projects keypoints with confidence ≥ 0.5 and non-zero depth using the intrinsics (depth in mm → m); publishes `/human_poses` and an annotated image on `/pose_estimation_image`. `person_id` here is just the per-frame detection index, **not** a stable identity.
- **`human_motion_refiner`**: subscribes to `/human_poses` + color image, and publishes `/human_poses_refined` (`SkeletonArray`) and `/visualization_skeletons` (`MarkerArray`, frame `camera`). Per callback it: rebuilds fixed 17×3 COCO arrays (NaN for missing joints), drops people whose centroid is >3 m away, assigns stable IDs with Hungarian matching against the previous frame (`hugarian_tracking`, which keeps module-level globals `prev`/`lost_ext`/`max_id` and a "lost" pool so IDs can be recovered), then keeps one `FLK` filter per tracked ID in `self.skeletons`, calling `correct()` with measurements or `predict()` when none are present.

- **`human_smplx_estimator`**: alternative to `human_pose_estimator` using Multi-HMR (RGB + `camera_info` only, no depth). The Multi-HMR repo must be cloned into `human_smplx_estimator/multihmr` (gitignored) with `SMPLX_NEUTRAL.npz` under `multihmr/models/smplx/`; the node `chdir`s there because Multi-HMR resolves `models/` relative to the cwd. Publishes `custom_msg/SmplxArray` on `/human_smplx` (betas, global_orient + body_pose as axis-angle, pelvis `transl`, 3D `joints` in the camera frame; hands and jaw are filled too; `joints` has all 127 SMPL-X joints) and a COCO-subset `SkeletonArray` on `/human_poses_smplx` (no Nose/ears). `smplx_recorder` (same package) subscribes to `/human_smplx` and writes an AMASS-style SMPL-X `.npz` on Ctrl+C: it follows one subject, rotates root orientation and pelvis into a Z-up frame, and converts the estimated pelvis position into the SMPL-X `transl` (pelvis − rest pelvis J0(betas), computed from `SMPLX_NEUTRAL.npz`). Not yet wired into the refiner, which still reads `/human_poses`. Requires CUDA.

- **`smplx_viewer`**: live 3D viewer for `/human_smplx` (`smplx_viewer` node). It vendors a subset of COMETH-viewer's `dynamic_viewer` (MIT, raylib/pyray) under `smplx_viewer/dynamic_viewer/` without `SceneNimble`/`SceneGRF` (no nimblephysics); the GLSL shaders in `dynamic_viewer/resources/` are installed through `package_data`. ROS spins in a background thread that keeps only the newest message; every raylib/GL call stays on the main thread. Message → viewer: R = Rx(-camera_tilt_deg) · diag(1,-1,-1) (optical frame → Y-up, the real camera at the origin looking down -z), SMPL-X `transl` = R·pelvis − J0(betas). All persons of a message are posed by one batched SMPL-X forward + vertex normals on `device` (`batched_smplx.py`, 8 persons ≈ 5.5 ms on the 4090 vs 72 ms with `SceneSMPL.update()` per person); entities are `MeshSMPL` (a `SceneSMPL` that only uploads the vertices and normals), whose initial mesh comes from a CPU copy of the model. Both models must be created with `flat_hand_mean=True` like the estimator (`SceneSMPL`'s own default is False, which would bend the fingers).

Keypoint naming is shared contract between nodes: both use the short COCO names (`Nose`, `LShoulder`, `RAnkle`, …) and the refiner maps them back with `COCO_KEYPOINT_NAMES.index(...)`. Keep the two lists in sync if you change either.

## FLK dependency

`FLK` (`from FLK import FLK`) is **not** in this repo or `requirements.txt`: it must be cloned manually into `src/human_motion_refiner/human_motion_refiner/FLK` (gitignored) per `README.md`, and its own install instructions followed. The refiner will fail to import without it.

## Gotchas

- Both nodes use `TimeSynchronizer` (exact match, queue 100), not `ApproximateTimeSynchronizer`; they only fire when all inputs carry identical stamps.
- `ament_python` packages install entry points into `lib/<pkg>` (see `setup.cfg`); rebuild with `colcon build` after changes unless using `--symlink-install`.
- Run the nodes with the venv active (`source .venv/bin/activate`, created with `--system-site-packages` so `rclpy` stays visible) and **without** `colcon build --symlink-install`: that variant writes a `#!/usr/bin/python3` shebang that bypasses the venv (no torch). Rebuild after editing a node.
- `human_motion_refiner` does `from FLK import FLK`, which only resolves when `FLK/` is on `PYTHONPATH` (a dir containing `FLK/`, not `human_motion_refiner/` itself, which would shadow the package). To run it on SMPL-X output: `ros2 run human_motion_refiner human_motion_refiner --ros-args -r /human_poses:=/human_poses_smplx`.
- `tools/bag_feeder.py` replays a bag into the camera topics (and can record estimator outputs). The NAS can be very slow (a few MB/s) and `rosbags` seeks a lot, so for repeated runs copy the bag to local disk first.
- Test data such as `~/nas/INDE/LAM/raw/rosbag/h0t0.bag` are ROS 1 librealsense bags (raw, unaligned depth, one `camera_info` with stamp 0) and cannot be played with `ros2 bag play`; read them with the `rosbags` package and republish color + `camera_info` with matching stamps.
- Offline accuracy pipeline for the arms: `tools/align_depth.py` (bag depth -> colour-aligned uint16 video) then `tools/refine_arms_depth.py npz depth.npy --out refined.npz` (depth correction of shoulder/elbow/wrist along the viewing ray + IK on collar/shoulder/elbow, validated on `h0t0` against Vicon: bias-free arm error 18.0 -> 13.0 mm). `tools/extract_kp2d.py` produces YOLOv8x-pose keypoints; they are not used by the final method (2D keypoints hurt depth when the arm is foreshortened). Analysis scripts and the Vicon comparison live in the gitignored `data/analysis/`.
- `tools/smooth_smplx.py in.npz out.npz --cutoff 8` (or `refine_arms_depth.py --lowpass 8`) is an offline zero-phase low-pass on AMASS-style SMPL-X files (quaternion filtering on a uniform grid); 8 Hz cuts arm jitter 3-4x without hurting accuracy on `h0t0`.
- Two production nodes in `human_smplx_estimator` share the pure-python modules `arm_refine.py` (depth measurement, causal/offline targets, closed-form and torch IK), `filters.py` (OneEuro, zero-phase low-pass), `amass.py`, `tracker.py`, `multihmr_wrapper.py` (GPU preprocessing) and `ros_common.py`: `smplx_realtime` (672_S, newest-frame-only worker thread, drops frames when late, causal pipeline; about 24 ms/frame on the RTX 4090, 30 Hz) and `smplx_offline` (896_L, unbounded queue, whole-sequence refinement on finish, writes AMASS .npz; finishes on Ctrl+C or `idle_timeout`). Measured on `h0t0` against Vicon (arm MPJPE / bias-free): Multi-HMR 896_L raw 34.5/18.0, real-time 672_S+depth 26.1/16.1 (672_S raw 40.6/25.6, 672_B+depth 30.9/18.5), offline 27.1/12.6. `smplx_realtime` and `smplx_offline` publish/consume the same topics as the plain estimator: do not run two of them at once. Never use `pkill -f` with a pattern that matches your own command line, and stop nodes with `kill -9` on the python process (the `ros2 run` wrapper survives).
- Fingers/wrist come from WiLoR (`hands.py`, clone in the gitignored `human_smplx_estimator/wilor` with `wilor_final.ckpt` and the user's `MANO_RIGHT.pkl`, no hand detector: crops from the projected SMPL-X hand joints, left hands mirrored). MANO and SMPL-X hand rest frames coincide (offset < 4 degrees, treated as identity); the crop camera is corrected with the viewing ray of the crop centre; wrist local rotation = forearm world^T R_wrist. Validated on h0t0 against MediaPipe 2D landmarks (`data/hands_eval/`): right hand fingertip/joint error 9.3 -> 6.4 px offline, 11.8 -> 8.6 px real time, left hand about unchanged (it rests on the thigh); the mirror convention is the only one that works (9.3 px vs 19-49 px for the alternatives). Real time runs WiLoR in a separate thread at `hands_hz`. Unit tests: `src/human_smplx_estimator/test/test_core.py` and `test_hands.py`.
- Offline hand refinement (`hands_fit.py`, `smplx_offline` param `hands_refine`): WiLoR pose as a prior, fitted to MediaPipe 2D landmarks over the whole sequence (robust reprojection loss, Gaussian prior on the change sigma_f=0.25, temporal smoothness), then the 8 Hz low-pass again; MediaPipe (Tasks API, `hand_landmarker.task` in `wilor/pretrained_models/`) runs per frame in the node. Results on h0t0: MediaPipe 2D error 10.2/6.4 -> 1.7/2.6 px (circular), left-hand surface agreement with the depth image 52% -> 82% and tip depth error 67 -> 11 mm (independent), right hand mixed (depth metrics slightly worse: 29 -> 34 mm); arm accuracy unchanged. Real time stays on WiLoR only.
