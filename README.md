# Particle Filter ROS2 Package

A ROS2 implementation of a particle filter for robot localization using an odometry motion model and a likelihood field sensor model. This implementation is done from scratch and does not use any starter code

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

This produces `~/map.pgm` and `~/map.yaml`, which are required by the particle filter node.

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
- The particle filter node (`particle_filter_publisher.py`)
- A nav2 map server serving the provided map
- ROS-Gazebo topic and service bridges for `/scan`, `/cmd_vel`, `/clock`, and `/world/default/dynamic_pose/info`

### Launch Parameters

| Parameter | Default | Description |
|---|---|---|
| `map_pgm_path` | `/home/johngalt/map7.pgm` | Path to the map `.pgm` image |
| `map_yaml_path` | `/home/johngalt/map7.yaml` | Path to the map `.yaml` metadata file |

### Node: `particle_filter_publisher.py`

The main particle filter node. On the first laser scan it initializes particles uniformly at random across the map, then runs the filter loop on a 0.5 s timer.

**Subscriptions:**
- `/odom` — odometry used by the motion model
- `/scan` — laser scan used by the sensor model
- `/world/default/dynamic_pose/info` — Gazebo ground truth pose (used for error evaluation)

**Publications:**
- `/waypoints` (`MarkerArray`) — particle cloud (blue arrows) and weighted mean estimate (large green arrow)

**Node Parameters:**

| Parameter | Default | Description |
|---|---|---|
| `map_pgm_path` | `""` | Path to the map `.pgm` image |
| `map_yaml_path` | `""` | Path to the map `.yaml` metadata file |
| `random_particle_ratio` | `0.05` | Fraction of particles replaced with random samples each iteration (0–1) |

To change the ratio at launch:
```bash
ros2 launch particle_filter_ros2 particle_filter.launch.py \
  map_pgm_path:=/path/to/map.pgm \
  map_yaml_path:=/path/to/map.yaml \
  random_particle_ratio:=0.1
```

### Models (`scripts/models/`)

**`odom_motion_model.py` — `OdomMotionModel`**
Implements the probabilistic odometry motion model. Takes a batch of particles and odometry poses, applies noisy motion deltas, and returns propagated pose estimates. Noise is controlled by parameters `a1`–`a4` (hardcoded to `0.2` each in the node).

**`lf_sensor_model.py` — `LfLidarModel`**
Implements the likelihood field sensor model. On construction it loads the map PGM and YAML, computes a distance transform from occupied cells, and stores it as `dist_matrix`. `get_prob_batch` evaluates the likelihood of a laser scan for a batch of particles using vectorized Gaussian scoring over all valid beams.

### RViz Visualization

The `/waypoints` MarkerArray topic contains two namespaces:
- `particles` — blue arrows, one per particle
- `estimate` — large green arrow showing the weighted mean pose estimate

Both namespaces must be enabled in the RViz MarkerArray display.

### Error Evaluation

When ground truth is available from Gazebo (`/world/default/dynamic_pose/info`), the node computes the error between the weighted mean estimate and the true robot pose each iteration and saves the results to the working directory:

- `pos_errors.npy` — position error (metres) over time
- `ang_errors.npy` — angular error (radians) over time

Load and plot them with:
```python
import numpy as np
import matplotlib.pyplot as plt

pos = np.load("pos_errors.npy")
ang = np.load("ang_errors.npy")

plt.plot(pos, label="Position error (m)")
plt.plot(ang, label="Angular error (rad)")
plt.legend()
plt.show()
```

### Custom Messages

- `MotionModelPose` — `float64 x`, `float64 y`, `float64 theta`
- `SensorModelProb` — `MotionModelPose pose`, `float32[] sensor_value`, `float64 prob`
