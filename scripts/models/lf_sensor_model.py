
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
        self._generate_distance_matrix(map_pgm_path, map_yaml_path)

    def _generate_distance_matrix(self, map_pgm_path, map_yaml_path):

        with open(map_yaml_path, 'r') as f:
            map_metadata = yaml.safe_load(f)

        resolution = map_metadata["resolution"]
        occupied_thresh = map_metadata["occupied_thresh"]
        free_thresh = map_metadata["free_thresh"]

        img = Image.open(map_pgm_path)
        img = np.array(img)
        img = np.minimum(img, 255.0)

        occupied_thresh = int((1 - occupied_thresh) * 255)
        occupied = img <= occupied_thresh  # True where occupied
        distance_map = distance_transform_edt(~occupied)
        distance_map = resolution*distance_map
        distance_map = np.minimum(distance_map, self.max_range)

        self.origin = map_metadata["origin"]
        self.resolution = map_metadata["resolution"]
        self.dist_matrix = distance_map

        # distance_map_img = (distance_map*255/self.max_range).astype(np.uint8)
        #
        # Image.fromarray(distance_map_img).save("distance_matrix.png")


    def get_prob(self, ranges: List[float], angle_min: float, angle_increment: float, pose: Tuple[float, float, float]):
        prob = 1
        for k in range(len(ranges)):
            scan_val = ranges[k]
            if math.isnan(scan_val) or math.isinf(scan_val):
                continue
            angle = angle_min + k*angle_increment
            x = pose[0] + scan_val*math.cos(pose[2] + angle)
            y = pose[1] + scan_val*math.sin(pose[2] + angle)
            col = int((x - self.origin[0]) / self.resolution)
            row = int((y - self.origin[1]) / self.resolution)
            row = np.clip(row, 0, self.dist_matrix.shape[0] - 1)
            col = np.clip(col, 0, self.dist_matrix.shape[1] - 1)
            dist = self.dist_matrix[row][col]
            prob = prob*norm.pdf(dist, 0, self.sigma_hit)

        return prob
