# CollaborICE: COMETH integration

## Installation
In the home directory: 
```
git clone https://github.com/PARCO-LAB/collaborice_ws.git
cd collaborice_cometh
python3 -m virtualenv .venv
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

### COMETH node

In the ws folder:
```
ros2 run cometh cometh
```

In case it does not work:
```
.venv/bin/python3 install/cometh/lib/cometh/cometh
```

### Visualization
To visualize the pipeline:
```
ros2 run rviz2 rviz2
​```
