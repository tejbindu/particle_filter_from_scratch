#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation
import math
import random
from particle_filter_ros2.msg import MotionModelPose

class ParticleFilterPublisher(Node):

    def __init__(self):
        super().__init__("odom_motion_model_publisher")

        self.odom_sub = self.create_subscription(Odometry, "/odom", self._odom_callback, 10)
        self.motion_model_pub = self.create_publisher(MotionModelPose, "/motion_model/pose", 10)
        self.particle_filters_pub = self.create_publisher("/PutNewMessageType here")
        self.prev_odom_pose = (0, 0, 0)
        self.pose = (0, 0, 0)

        self.noise_params = (0.1, 0.1, 0.1, 0.1)

    def _odom_callback(self, msg: Odometry):
        
        odom_pose = self._extract_pose_from_odom(msg)
        prev_odom_pose = self.prev_odom_pose
        x, y, theta = self.pose
        a1, a2, a3, a4 = self.noise_params
        d_odom_x = odom_pose[0]-prev_odom_pose[0]
        d_odom_y = odom_pose[1]-prev_odom_pose[1]
        d_odom_rot1 = math.atan2(d_odom_y, d_odom_x) - prev_odom_pose[2]
        d_odom_trans = math.sqrt(d_odom_x**2 + d_odom_y**2)
        d_odom_rot2 = odom_pose[2] - odom_pose[1] - d_odom_rot1
        d_rot1 = d_odom_rot1 - random.normalvariate(0, math.sqrt(a1*(d_odom_rot1**2) + a2*(d_odom_trans**2)))
        d_trans = d_odom_trans - random.normalvariate(a3*(d_odom_trans**2) + a4*(d_odom_rot1**2) + a4*(d_odom_rot2**2))
        d_rot2 = d_odom_rot2 - random.normalvariate(a1*(d_odom_rot2**2) + a2*(d_odom_trans**2))
        x_new = x + d_trans*math.cos(theta + d_rot1)
        y_new = y + d_trans*math.sin(theta + d_rot1)
        theta_new = theta + d_rot1 + d_rot2

        self.prev_odom_pose = odom_pose
        self.pose = (x_new, y_new, theta_new)

        msg = MotionModelPose()
        msg.x = self.pose[0]
        msg.y = self.pose[1]
        msg.theta = self.pose[2]

        self.motion_model_pub.publish(msg)
        
        return self.pose

    def _extract_pose_from_odom(self, msg: Odometry):

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w

        # Using scipy (no tf needed in ROS 2)
        r = Rotation.from_quat([qx, qy, qz, qw])
        roll, pitch, yaw = r.as_euler('xyz', degrees=False)
        return (x, y, yaw)

def main(args=None):
    try:
        rclpy.init(args=args)
        node = OdomMotionModelPublisher()
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__=="__main__":
    main()
