# Particle Filter ROS2 Package

A ROS2 implementation of a particle filter for robot localization using an odometry motion model and a likelihood field sensor model.

## Dependencies

- ROS2 Jazzy
- TurtleBot3 simulation packages (`turtlebot3_gazebo`, `turtlebot3_teleop`)
- `numpy`
- `scipy`
- `Pillow` (PIL)

Install Python dependencies:
```bash
pip install numpy scipy Pillow
```

## Installation

### Install ROS2 Jazzy
Follow the instructions at: https://docs.ros.org/en/jazzy/Installation.html (install `ros-jazzy-desktop`)

### Create a ROS2 Workspace
```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws
colcon build
```

### Install TurtleBot3 Simulation
Follow the instructions at: https://emanual.robotis.com/docs/en/platform/turtlebot3/quick-start/ and install `turtlebot3_simulations` into the same workspace.

### Build This Package
```bash
colcon build
```

## Generating a Map

### Launch SLAM
```bash
export TURTLEBOT3_MODEL=burger
ros2 launch turtlebot3_cartographer cartographer.launch.py use_sim_time:=True
```

### Teleoperate the Robot
In a separate terminal, drive the robot to build the map:
```bash
export TURTLEBOT3_MODEL=burger
ros2 run turtlebot3_teleop teleop_keyboard
```

### Save the Map
Once the map looks complete:
```bash
ros2 run nav2_map_server map_saver_cli -f ~/map
```

This produces `~/map.pgm` and `~/map.yaml`, which are required by the sensor model node.

## Running the Particle Filter

### Launch
```bash
cd ~/ros2_ws
source install/setup.bash
export TURTLEBOT3_MODEL=burger
ros2 launch particle_filter_ros2 particle_filter.launch.py \
  map_pgm_path:=/path/to/map.pgm \
  map_yaml_path:=/path/to/map.yaml
```

This starts:
- Gazebo with the TurtleBot3 house world
- RViz2 (with the nav2 default view)
- A static `map → odom` TF transform
- The odometry motion model node (`/motion_model/pose`)
- The likelihood field sensor model node (`/sensor_model/prob`)
- ROS-Gazebo topic and service bridges for `/scan`, `/cmd_vel`, `/clock`

### Nodes

**`odom_motion_model_publisher.py`**
Subscribes to `/odom` and applies the probabilistic odometry motion model (with configurable noise parameters `a1`–`a4`) to propagate a pose estimate. Publishes the result on `/motion_model/pose` as a `MotionModelPose` message.

**`lf_sensor_model_publisher.py`**
Subscribes to `/motion_model/pose` and `/scan`. On the first laser scan received, it loads the map PGM and YAML files and computes a likelihood field (distance transform from occupied cells). On a 0.5 s timer it evaluates the sensor model probability for the current pose and publishes it on `/sensor_model/prob` as a `SensorModelProb` message. Also saves a `distance_matrix.png` visualization to the working directory.

Parameters (passed via launch file):
| Parameter | Description |
|---|---|
| `map_pgm_path` | Path to the map `.pgm` image |
| `map_yaml_path` | Path to the map `.yaml` metadata file |

### Custom Messages

- `MotionModelPose` — `float64 x`, `float64 y`, `float64 theta`
- `SensorModelProb` — `MotionModelPose pose`, `float32[] sensor_value`, `float64 prob`
