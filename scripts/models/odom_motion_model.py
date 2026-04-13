
from typing import Tuple
import math
import random

class OdomMotionModel(object):

    def __init__(self, noise_params: Tuple[float, float, float, float]):
        self.noise_params = noise_params

    def sample(self, prev_pose: Tuple[float, float, float], current_odom_pose: Tuple[float, float, float], prev_odom_pose: Tuple[float, float, float]) -> Tuple[float, float, float]:

        a1, a2, a3, a4 = self.noise_params
        x, y, theta = prev_pose
        d_odom_x = current_odom_pose[0]-prev_odom_pose[0]
        d_odom_y = current_odom_pose[1]-prev_odom_pose[1]
        d_odom_trans = math.sqrt(d_odom_x**2 + d_odom_y**2)
        d_odom_rot1 = math.atan2(d_odom_y, d_odom_x) - prev_odom_pose[2] if d_odom_trans > 1e-6 else 0.0
        d_odom_rot2 = current_odom_pose[2] - prev_odom_pose[2] - d_odom_rot1
        d_rot1 = d_odom_rot1 - random.normalvariate(0, math.sqrt(a1*(d_odom_rot1**2) + a2*(d_odom_trans**2)))
        d_trans = d_odom_trans - random.normalvariate(0, math.sqrt(a3*(d_odom_trans**2) + a4*(d_odom_rot1**2) + a4*(d_odom_rot2**2)))
        d_rot2 = d_odom_rot2 - random.normalvariate(0, math.sqrt(a1*(d_odom_rot2**2) + a2*(d_odom_trans**2)))
        x_new = x + d_trans*math.cos(theta + d_rot1)
        y_new = y + d_trans*math.sin(theta + d_rot1)
        theta_new = (theta + d_rot1 + d_rot2 + math.pi) % (2 * math.pi) - math.pi

        return (x_new, y_new, theta_new)
