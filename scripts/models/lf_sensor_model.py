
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
        print(img)
        print(img.shape)
        print(img.max(), img.min())
        # img = np.minimum(img, 255.0)
        # img = img/255.0
        print(img)

        occupied_thresh = occupied_thresh*255.0
        occupied = img >= occupied_thresh  # True where occupied
        distance_map = distance_transform_edt(~occupied)

        distance_map_img = (distance_map*255/distance_map.max()).astype(np.uint8)

        Image.fromarray(distance_map_img).save("my_distance_matrix1.png")

        distance_map = resolution*distance_map
        # distance_map = np.minimum(distance_map, self.max_range)
        # distance_map = np.flipud(distance_map)

        self.dist_matrix = distance_map


    def get_prob(self, ranges: List[float], angle_min: float, angle_increment: float, pose: Tuple[float, float, float]):
        ranges = np.array(ranges)
        valid = np.isfinite(ranges) & (ranges < self.max_range)
        ranges = ranges[valid]

        angles = angle_min + np.where(valid)[0] * angle_increment
        x = pose[0] + ranges * np.cos(pose[2] + angles)
        y = pose[1] + ranges * np.sin(pose[2] + angles)

        # cols = np.clip(((x - self.origin[0]) / self.resolution).astype(int), 0, self.dist_matrix.shape[1] - 1)
        # rows = np.clip(((y - self.origin[1]) / self.resolution).astype(int), 0, self.dist_matrix.shape[0] - 1)
        cols = np.clip(((y - self.origin[1])/self.resolution).astype(int), 0, self.dist_matrix.shape[1]-1)
        rows = np.clip(((x - self.origin[0])/self.resolution + self.dist_matrix.shape[0]).astype(int), 0, self.dist_matrix.shape[0]-1)

        dists = self.dist_matrix[rows, cols]
        print("dists min/max:", dists.min(), dists.max(), "pose:", pose)
        log_prob = np.sum(norm.logpdf(dists, 0, self.sigma_hit))
        prob = np.exp(log_prob)
        return prob
