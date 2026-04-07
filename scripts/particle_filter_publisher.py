#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
import math
import random
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from models.odom_motion_model import OdomMotionModel
from models.lf_sensor_model import LfLidarModel
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Quaternion
import time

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

        self.map_pgm_path = self.get_parameter("map_pgm_path").value
        self.map_yaml_path = self.get_parameter("map_yaml_path").value

        self.noise_params = (0.1, 0.1, 0.1, 0.1)
        self.motion_model = OdomMotionModel(self.noise_params)

        self.sigma_hit = 0.2
        self.max_range = None
        self.first_scan_flag = True
        self.sensor_model = None

        self.odom_sub = self.create_subscription(Odometry, "/odom", self._odom_callback, 10)
        self.lidar_sub = self.create_subscription(LaserScan, "/scan", self._lidar_callback, 10)
        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/waypoints',
            10
        )

        self.num_particles = 500
        self.particles = [(0, 0, 0) for _ in range(self.num_particles)]
        # self.particle_filters_pub = self.create_publisher("/PutNewMessageType here", "/particle_filter/particles", 10)
        self.prev_odom_pose = (0, 0, 0)
        self.current_odom_pose = (0, 0, 0)
        self.scan = None

        self.timer = self.create_timer(0.5, self._pub_particles_callback)
        print("Init Successful!")

    def _pub_particles_callback(self):

        start = time.time()
        if self.sensor_model is None:
            return -1

        scan = self.scan
        
        pose_estimates = []
        weights = []
        particles = []

        for i in range(self.num_particles):
            pose_estimate = self.motion_model.sample(self.particles[i],self.current_odom_pose, self.prev_odom_pose)
            prob = self.sensor_model.get_prob(scan.ranges, scan.angle_min, scan.angle_increment, pose_estimate)
            weights.append(prob)
            pose_estimates.append(pose_estimate)

        indices = [i for i in range(self.num_particles)]
        
        for i in range(self.num_particles):
            index = random.choices(indices, weights)[0]
            particle = pose_estimates[index]
            particles.append(particle)

        self.particles = particles

        end = time.time()
        print("total time: ", end-start)
        self._publish_markers()
        return particles
    
    def _publish_markers(self):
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
            marker.pose.position.x = random.uniform(-5, 5)
            marker.pose.position.y = random.uniform(-5, 5)
            marker.pose.position.z = 0.0

            # Orientation
            marker.pose.orientation = quaternion_from_yaw(theta)

            # Size
            marker.scale.x = 0.2
            marker.scale.y = 0.05
            marker.scale.z = 0.05

            # Color (red)
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0

            # Lifetime
            marker.lifetime.sec = 0
            marker.lifetime.nanosec = int(0.7 * 1e9)

            marker_array.markers.append(marker)

        self.marker_pub.publish(marker_array)

    def _odom_callback(self, msg: Odometry):
        
        odom_pose = self._extract_pose_from_odom(msg)
        self.prev_odom_pose = self.current_odom_pose
        self.current_odom_pose = odom_pose

    def _lidar_callback(self, msg: LaserScan):
        
        self.scan = msg
        if self.first_scan_flag:
            self.max_range = msg.range_max
            self.sensor_model = LfLidarModel(self.sigma_hit, self.max_range, self.map_pgm_path, self.map_yaml_path)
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
