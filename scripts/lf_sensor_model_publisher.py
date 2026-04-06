#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from scipy.spatial.transform import Rotation
import math
import random
from particle_filter_ros2.msg import MotionModelPose
from particle_filter_ros2.msg import SensorModelProb
from sensor_msgs.msg import LaserScan
from PIL import Image
from scipy.ndimage import distance_transform_edt
import yaml
import numpy as np

class LFSensorModelPublisher(Node):

    def __init__(self):
        super().__init__("odom_motion_model_publisher")

        self.declare_parameter("map_pgm_path", "")
        self.declare_parameter("map_yaml_path", "")

        self.map_pgm_path = self.get_parameter("map_pgm_path").value
        self.map_yaml_path = self.get_parameter("map_yaml_path").value

        self.motion_model_sub = self.create_subscription(MotionModelPose, "/motion_model/pose", self._motion_model_callback, 10)
        self.lidar_sub = self.create_subscription(LaserScan, "/scan", self._lidar_callback, 10)
        self.sensor_prob_pub = self.create_publisher(SensorModelProb, "/sensor_model/prob", 10)
        self.timer = self.create_timer(0.5, self._pub_sensor_model_callback)
        self.dist_matrix = None 
        self.origin = None
        self.resolution = None
        self.prev_odom_pose = None
        self.pose = None
        self.scan = None
        self.max_range = None
        self.first_scan_flag = True
        self.sigma_hit = 0.2

    def _pub_sensor_model_callback(self):
        if self.scan is None or self.pose is None or self.origin is None or self.resolution is None or self.dist_matrix is None:
            return 0
        scan = self.scan
        angle_min = scan.angle_min
        angle_increment = scan.angle_increment
        pose = self.pose
        prob = 1
        for k in range(len(scan.ranges)):
            scan_val = scan.ranges[k]
            if math.isnan(scan_val) or math.isinf(scan_val):
                continue
            angle = angle_min + k*angle_increment
            x = pose.x + scan_val*math.cos(pose.theta + angle)
            y = pose.y + scan_val*math.sin(pose.theta + angle)
            col = int((x - self.origin[0]) / self.resolution)
            row = int((y - self.origin[1]) / self.resolution)
            row = np.clip(row, 0, self.dist_matrix.shape[0] - 1)
            col = np.clip(col, 0, self.dist_matrix.shape[1] - 1)
            dist = self.dist_matrix[row][col]
            prob = prob*random.normalvariate(dist**2, self.sigma_hit)

        msg = SensorModelProb()
        msg.pose = pose
        msg.sensor_value = scan.ranges
        msg.prob = prob
        self.sensor_prob_pub.publish(msg)
        return prob


    def _generate_distance_matrix(self, map_pgm_path, map_yaml_path):

        with open(map_yaml_path, 'r') as f:
            map_metadata = yaml.safe_load(f)

        resolution = map_metadata["resolution"]
        occupied_thresh = map_metadata["occupied_thresh"]
        free_thresh = map_metadata["free_thresh"]
        self.origin = map_metadata["origin"]
        self.resolution = map_metadata["resolution"]

        img = Image.open(map_pgm_path)
        img = np.array(img)
        img = np.minimum(img, 255.0)

        occupied_thresh = int((1 - occupied_thresh) * 255)
        occupied = img <= occupied_thresh  # True where occupied
        distance_map = distance_transform_edt(~occupied)
        distance_map = resolution*distance_map
        distance_map = np.minimum(distance_map, self.max_range)

        distance_map_img = (distance_map*255/self.max_range).astype(np.uint8)

        Image.fromarray(distance_map_img).save("distance_matrix.png")
        return distance_map

    def _motion_model_callback(self, msg: MotionModelPose):
        self.pose = msg

    def _lidar_callback(self, msg: LaserScan):
        self.scan = msg
        if self.first_scan_flag:
            self.max_range = msg.range_max
            self.dist_matrix = self._generate_distance_matrix(self.map_pgm_path, self.map_yaml_path)
            self.first_scan_flag = False


def main(args=None):
    try:
        rclpy.init(args=args)
        node = LFSensorModelPublisher()
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__=="__main__":
    main()
