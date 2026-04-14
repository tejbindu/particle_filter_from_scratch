#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
import math
import random
import numpy as np
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from models.odom_motion_model import OdomMotionModel
from models.lf_sensor_model import LfLidarModel
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Quaternion
from tf2_msgs.msg import TFMessage
import time

np.set_printoptions(threshold=np.inf)

def quaternion_from_yaw(yaw):
    """Convert theta (yaw) to quaternion"""
    qx = 0.0
    qy = 0.0
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    return Quaternion(x=qx, y=qy, z=qz, w=qw)

class ParticleFilterPublisher(Node):

    def __init__(self):
        super().__init__("particle_filter_publisher")

        self.declare_parameter("map_pgm_path", "")
        self.declare_parameter("map_yaml_path", "")
        self.declare_parameter("random_particle_ratio", 0.05)

        self.map_pgm_path = self.get_parameter("map_pgm_path").value
        self.map_yaml_path = self.get_parameter("map_yaml_path").value
        self.random_particle_ratio = self.get_parameter("random_particle_ratio").value

        self.noise_params = (0.2, 0.2, 0.2, 0.2)
        self.motion_model = OdomMotionModel(self.noise_params)

        self.sigma_hit = 0.2
        self.max_range = None
        self.first_scan_flag = True
        self.sensor_model = None

        self.odom_sub = self.create_subscription(Odometry, "/odom", self._odom_callback, 10)
        self.lidar_sub = self.create_subscription(LaserScan, "/scan", self._lidar_callback, 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/waypoints', 10)
        self.gz_pose_sub = self.create_subscription(TFMessage, "/world/default/dynamic_pose/info", self._gz_pose_callback, 10)

        self.ground_truth_pose = None

        self.pos_errors = []
        self.ang_errors = []  # (x, y, yaw) from Gazebo

        self.num_particles = 1000
        self.particles = None  # initialized after sensor model loads
        # self.particle_filters_pub = self.create_publisher("/PutNewMessageType here", "/particle_filter/particles", 10)
        self.prev_odom_pose = (0, 0, 0)
        self.current_odom_pose = (0, 0, 0)
        self.scan = None

        self.timer = self.create_timer(0.5, self._pub_particles_callback)
        print("Init Successful!")

    def _init_particles_random(self):
        sm = self.sensor_model
        rows, cols = sm.dist_matrix.shape
        max_x = sm.origin[0] + cols * sm.resolution
        max_y = sm.origin[1] + rows * sm.resolution
        self.particles = np.array([
            (random.uniform(sm.origin[0], max_x),
             random.uniform(sm.origin[1], max_y),
             random.uniform(-math.pi, math.pi))
            for _ in range(self.num_particles)
        ])

    def _random_particles(self, n):
        sm = self.sensor_model
        rows, cols = sm.dist_matrix.shape
        max_x = sm.origin[0] + cols * sm.resolution
        max_y = sm.origin[1] + rows * sm.resolution
        return np.column_stack([
            np.random.uniform(sm.origin[0], max_x, n),
            np.random.uniform(sm.origin[1], max_y, n),
            np.random.uniform(-math.pi, math.pi, n),
        ])

    def _pub_particles_callback(self):

        if self.sensor_model is None or self.particles is None:
            return -1

        scan = self.scan
        current_odom_pose = self.current_odom_pose
        prev_odom_pose = self.prev_odom_pose
        
        pose_estimates = self.motion_model.sample_batch(self.particles, current_odom_pose, prev_odom_pose)
        
        weights = self.sensor_model.get_prob_batch(scan.ranges, scan.angle_min, scan.angle_increment, pose_estimates)
        weights = weights / weights.sum()

        print("Estimates: ", pose_estimates)
        print("Weights: ", weights)
        print("prev particles: ", self.particles)

        indices = random.choices(range(self.num_particles), weights, k=self.num_particles)

        print("Indices: ", indices)

        w = [weights[i] for i in set(indices)]
        print("Weights of selected indices: ", w)

        self.particles = np.array([pose_estimates[i] for i in indices])

        # weighted mean estimate before random injection
        resampled_weights = np.array([weights[i] for i in indices])
        resampled_weights /= resampled_weights.sum()
        est = np.average(self.particles, axis=0, weights=resampled_weights)

        # log error against ground truth
        if self.ground_truth_pose is not None:
            gt = self.ground_truth_pose
            pos_err = math.sqrt((est[0] - gt[0])**2 + (est[1] - gt[1])**2)
            ang_err = abs((est[2] - gt[2] + math.pi) % (2 * math.pi) - math.pi)
            print(f"Error — position: {pos_err:.3f} m, angle: {math.degrees(ang_err):.2f} deg")
            self.pos_errors.append(pos_err)
            self.ang_errors.append(ang_err)
            np.save("pos_errors.npy", np.array(self.pos_errors))
            np.save("ang_errors.npy", np.array(self.ang_errors))

        # replace a random subset with random particles for recovery
        n_random = max(1, int(self.num_particles * self.random_particle_ratio))
        replace_indices = np.random.choice(self.num_particles, size=n_random, replace=False)
        self.particles[replace_indices] = self._random_particles(n_random)

        print("next particles: ", self.particles)

        self._publish_markers(est)
        self.prev_odom_pose = current_odom_pose
        return self.particles
    
    def _publish_markers(self, est):
        marker_array = MarkerArray()
        for i, (x, y, theta) in enumerate(self.particles):
            marker = Marker()

            marker.header.frame_id = "map"
            marker.header.stamp = self.get_clock().now().to_msg()

            marker.ns = "particles"
            marker.id = i

            marker.type = Marker.ARROW
            marker.action = Marker.ADD

            # Position
            marker.pose.position.x = x
            marker.pose.position.y = y
            marker.pose.position.z = 0.0

            # Orientation
            marker.pose.orientation = quaternion_from_yaw(theta)

            # Size
            marker.scale.x = 0.1
            marker.scale.y = 0.05
            marker.scale.z = 0.05

            # Color (blue)
            marker.color.r = 0.0
            marker.color.g = 0.0
            marker.color.b = 1.0
            marker.color.a = 1.0

            # Lifetime
            marker.lifetime.sec = 0
            marker.lifetime.nanosec = int(0.5 * 1e9)

            marker_array.markers.append(marker)

        # large green arrow for the estimated pose
        est_marker = Marker()
        est_marker.header.frame_id = "map"
        est_marker.header.stamp = self.get_clock().now().to_msg()
        est_marker.ns = "estimate"
        est_marker.id = 0
        est_marker.type = Marker.ARROW
        est_marker.action = Marker.ADD
        est_marker.pose.position.x = est[0]
        est_marker.pose.position.y = est[1]
        est_marker.pose.position.z = 0.0
        est_marker.pose.orientation = quaternion_from_yaw(est[2])
        est_marker.scale.x = 0.5
        est_marker.scale.y = 0.15
        est_marker.scale.z = 0.15
        est_marker.color.r = 0.0
        est_marker.color.g = 1.0
        est_marker.color.b = 0.0
        est_marker.color.a = 1.0
        est_marker.lifetime.sec = 0
        est_marker.lifetime.nanosec = int(0.5 * 1e9)
        marker_array.markers.append(est_marker)

        self.marker_pub.publish(marker_array)

    def _gz_pose_callback(self, msg: TFMessage):
        for transform in msg.transforms:
            if transform.child_frame_id == "burger":
                t = transform.transform.translation
                q = transform.transform.rotation
                r = Rotation.from_quat([q.x, q.y, q.z, q.w])
                _, _, yaw = r.as_euler('xyz', degrees=False)
                self.ground_truth_pose = (t.x, t.y, yaw)
                return

    def _odom_callback(self, msg: Odometry):
        
        odom_pose = self._extract_pose_from_odom(msg)
        self.current_odom_pose = odom_pose

    def _lidar_callback(self, msg: LaserScan):
        
        self.scan = msg
        if self.first_scan_flag:
            print("First scan")
            self.max_range = msg.range_max
            self.sensor_model = LfLidarModel(self.sigma_hit, self.max_range, self.map_pgm_path, self.map_yaml_path)
            self._init_particles_random()
            self.first_scan_flag = False

    def _extract_pose_from_odom(self, msg: Odometry):

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w

        r = Rotation.from_quat([qx, qy, qz, qw])
        roll, pitch, yaw = r.as_euler('xyz', degrees=False)
        return (x, y, yaw)

def main(args=None):
    try:
        rclpy.init(args=args)
        node = ParticleFilterPublisher()
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass

if __name__=="__main__":
    main()
