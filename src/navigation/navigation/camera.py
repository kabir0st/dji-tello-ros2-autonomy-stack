from pathlib import Path

import numpy as np
import yaml


class Camera:
    # just camera settings and calibrations
    def __init__(self, path, tilt):
        cal = yaml.safe_load(Path(path).read_text())
        self.K = np.array(cal['camera_matrix']['data']).reshape(3, 3)
        self.dist = np.array(cal['distortion_coefficients']['data'])
        self.width, self.height = cal['image_width'], cal['image_height']
        # rad, below level when the drone is level
        self.tilt = tilt 