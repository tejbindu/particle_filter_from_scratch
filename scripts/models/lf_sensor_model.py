
import math
import random
from PIL import Image
from scipy.ndimage import distance_transform_edt
import yaml
import numpy as np
from typing import Tuple, List
from scipy.stats import norm

class LfLidarModel(object):
    
    def __init__(self, sigma_hit: float, max_range: float, map_pgm_path: str, map_yaml_path):
        self.sigma_hit = sigma_hit
        self.max_range = max_range
        self.dist_matrix = None
        self.resolution = None
        self.origin = None
        _ = self._generate_distance_matrix(map_pgm_path, map_yaml_path)

    def _generate_distance_matrix(self, map_pgm_path, map_yaml_path):

        print("Generating distance matrix!!")
        with open(map_yaml_path, 'r') as f:
            map_metadata = yaml.safe_load(f)

        self.origin = map_metadata["origin"]
        self.resolution = map_metadata["resolution"]

        resolution = map_metadata["resolution"]
        occupied_thresh = map_metadata["occupied_thresh"]
        free_thresh = map_metadata["free_thresh"]

        img = Image.open(map_pgm_path)
        img = np.array(img)
        # print(img)
        # print(img.shape)
        # print(img.max(), img.min())
        # img = np.minimum(img, 255.0)
        # img = img/255.0
        # print(img)

        occupied = (img <= occupied_thresh*255)  # True where occupied
        distance_map = distance_transform_edt(~occupied)
        # import sys
        #
        # # Set threshold to infinity to prevent truncation
        # np.set_printoptions(threshold=sys.maxsize)
        # print("Sum: ", distance_map.sum())

        distance_map_img = (distance_map*255/distance_map.max()).astype(np.uint8)

        Image.fromarray(distance_map_img).save("my_distance_matrix1.png")

        distance_map = resolution*distance_map
        # distance_map = np.minimum(distance_map, self.max_range)
        # distance_map = np.flipud(distance_map)

        self.dist_matrix = distance_map
        # print("Sum: ", self.dist_matrix.sum())
        # print(self.dist_matrix)


    def get_prob(self, ranges: List[float], angle_min: float, angle_increment: float, pose: Tuple[float, float, float]):
        ranges = np.array(ranges)
        valid = np.isfinite(ranges) & (ranges < self.max_range)
        ranges = ranges[valid]

        angles = angle_min + np.where(valid)[0] * angle_increment
        x = pose[0] + ranges * np.cos(pose[2] + angles)
        y = pose[1] + ranges * np.sin(pose[2] + angles)

        # cols = np.clip(((x - self.origin[0]) / self.resolution).astype(int), 0, self.dist_matrix.shape[1] - 1)
        # rows = np.clip(((y - self.origin[1]) / self.resolution).astype(int), 0, self.dist_matrix.shape[0] - 1)
        rows = np.clip(((self.origin[1] - y)/self.resolution + self.dist_matrix.shape[0]).astype(int), 0, self.dist_matrix.shape[0]-1)
        cols = np.clip(((x - self.origin[0])/self.resolution).astype(int), 0, self.dist_matrix.shape[1]-1)

        # print("RowCols: ")
        # print(rows, cols)

        dists = self.dist_matrix[rows, cols]
        # print(dists)
        # print("dists min/max:", dists.min(), dists.max(), "pose:", pose)
        log_prob = np.sum(norm.logpdf(dists, 0, self.sigma_hit))
        prob = np.exp(log_prob)
        return prob


    def get_prob_batch(self, ranges, angle_min, angle_increment, poses):
        ranges = np.asarray(ranges)

        # --- Precompute valid beams (ONCE) ---
        valid = np.isfinite(ranges) & (ranges < self.max_range)
        ranges = ranges[valid]

        angles = angle_min + np.where(valid)[0] * angle_increment

        N = poses.shape[0]
        B = ranges.shape[0]  # number of beams

        # --- Expand for broadcasting ---
        theta = poses[:, 2][:, None]        # (N, 1)
        x0 = poses[:, 0][:, None]           # (N, 1)
        y0 = poses[:, 1][:, None]           # (N, 1)

        ranges = ranges[None, :]            # (1, B)
        angles = angles[None, :]            # (1, B)

        # --- Compute endpoints for ALL particles ---
        x = x0 + ranges * np.cos(theta + angles)   # (N, B)
        y = y0 + ranges * np.sin(theta + angles)   # (N, B)

        # --- Map to grid indices ---
        rows = ((self.origin[1] - y) / self.resolution + self.dist_matrix.shape[0]).astype(int)
        cols = ((x - self.origin[0]) / self.resolution).astype(int)

        rows = np.clip(rows, 0, self.dist_matrix.shape[0] - 1)
        cols = np.clip(cols, 0, self.dist_matrix.shape[1] - 1)

        # --- Lookup distances ---
        dists = self.dist_matrix[rows, cols]   # (N, B)

        # --- Compute log probabilities (vectorized) ---
        # Equivalent to norm.logpdf(dists, 0, sigma)
        log_probs = -0.5 * (dists / self.sigma_hit)**2 \
                    - np.log(self.sigma_hit * np.sqrt(2 * np.pi))

        # Sum over beams → one value per particle
        log_prob_per_particle = np.sum(log_probs, axis=1)   # (N,)

        return np.exp(log_prob_per_particle)
