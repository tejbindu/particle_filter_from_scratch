
from typing import Tuple
import math
import random
import numpy as np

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


    def sample_batch(self, particles, current_odom_pose, prev_odom_pose):

        a1, a2, a3, a4 = self.noise_params

        N = particles.shape[0]

        x = particles[:, 0]
        y = particles[:, 1]
        theta = particles[:, 2]

        # Odometry deltas (same for all particles)
        d_odom_x = current_odom_pose[0] - prev_odom_pose[0]
        d_odom_y = current_odom_pose[1] - prev_odom_pose[1]

        d_odom_trans = np.sqrt(d_odom_x**2 + d_odom_y**2)

        if d_odom_trans > 1e-6:
            d_odom_rot1 = np.arctan2(d_odom_y, d_odom_x) - prev_odom_pose[2]
        else:
            d_odom_rot1 = 0.0

        d_odom_rot2 = current_odom_pose[2] - prev_odom_pose[2] - d_odom_rot1

        # --- Noise standard deviations ---
        std_rot1 = np.sqrt(a1 * d_odom_rot1**2 + a2 * d_odom_trans**2)
        std_trans = np.sqrt(a3 * d_odom_trans**2 +
                            a4 * d_odom_rot1**2 +
                            a4 * d_odom_rot2**2)
        std_rot2 = np.sqrt(a1 * d_odom_rot2**2 + a2 * d_odom_trans**2)

        # --- Vectorized noise sampling ---
        d_rot1 = d_odom_rot1 - np.random.normal(0, std_rot1, size=N)
        d_trans = d_odom_trans - np.random.normal(0, std_trans, size=N)
        d_rot2 = d_odom_rot2 - np.random.normal(0, std_rot2, size=N)

        # --- Apply motion ---
        theta_new = theta + d_rot1 + d_rot2

        x_new = x + d_trans * np.cos(theta + d_rot1)
        y_new = y + d_trans * np.sin(theta + d_rot1)

        # Normalize angle to [-pi, pi]
        theta_new = (theta_new + np.pi) % (2 * np.pi) - np.pi

        return np.stack((x_new, y_new, theta_new), axis=1)

