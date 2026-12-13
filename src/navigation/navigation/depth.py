"""
Depth from the front camera: things in the way and the tabletop above. No ROS code.

Depth Anything V2 (small, indoor) gives every pixel a distance. Its proportions are good but its
metres are not, so each picture is scaled with the floor: the drone knows its height, so it knows
how far away the floor at the bottom of the picture is.
"""
import math

import cv2
from navigation.utils import camera_to_body
import numpy as np
import onnxruntime

SIZE = 518                       # px, the model takes a square picture
EVERY = 7                        # use every 7th pixel: 74 x 74 points are plenty
SEE = 1.5                        # m: farther things are not trusted
NEAR = 0.4                       # m: what is closer reads far too close, so it is put here
BAND = 0.12                      # m above and below the drone: what is there is in the way
BEARINGS = np.radians(np.arange(-26, 27, 2))       # the directions things are looked for in
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def load(path):
    """Open a model. Four threads: the rest of the laptop has to fly the drone."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    return onnxruntime.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


class Depth:

    def __init__(self, path, camera):
        self.model = load(path)
        self.tilt = camera.tilt
        at = np.arange(EVERY // 2, SIZE, EVERY) + 0.5
        u, v = np.meshgrid(at * camera.width / SIZE, at * camera.height / SIZE)
        pixels = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
        xy = cv2.undistortPoints(pixels, camera.K, camera.dist).reshape(*u.shape, 2)
        self.rays = np.stack([xy[..., 0], xy[..., 1], np.ones(u.shape)])     # 1 m deep

    def picture(self, bgr):
        """Run the model: the distance into the picture at each of the points."""
        rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE)), cv2.COLOR_BGR2RGB) / 255
        image = ((rgb - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)[None]
        return self.model.run(None, {'image': image})[0][0][EVERY // 2::EVERY, EVERY // 2::EVERY]

    def points(self, depth, pitch, height):
        """Turn depths into points seen from the drone, in m: forward, left, up."""
        rays = camera_to_body(self.rays, self.tilt + pitch)
        low = slice(-depth.shape[0] // 5, None)         # the floor fills most of the bottom rows
        floor = height / np.maximum(-rays[2, low], 0.05)
        # things on the floor are closer than the floor and push this up: stay below the middle
        scale = np.percentile(floor / depth[low], 35)
        return rays * depth * scale


def things(points):
    """Return the distance to the nearest thing at flying height in each of BEARINGS, or inf."""
    forward, left, up = points
    distance = np.hypot(forward, left)
    near = (np.abs(up) < BAND) & (distance < SEE)
    bins = np.round((np.arctan2(left, forward) - BEARINGS[0]) / (BEARINGS[1] - BEARINGS[0]))
    ranges = np.full(len(BEARINGS), np.inf)
    ok = near & (bins >= 0) & (bins < len(BEARINGS))
    np.minimum.at(ranges, bins[ok].astype(int), distance[ok])
    return np.maximum(ranges, NEAR)


def height_from_top(points, height, tabletop):
    """
    Return the drone's height worked out from the tabletop above, or None if none is in view.

    Floor to tabletop must be the known height of the table, whatever the scale of the depths.
    """
    rows = points.shape[1]
    middle = slice(points.shape[2] // 4, -points.shape[2] // 4)
    top, below = (np.median(points[2, part, middle])
                  for part in (slice(0, rows // 20), slice(rows // 12, rows // 8)))
    # a tabletop is equally high in both rows; a wall gets higher towards the top of the picture
    if below < 0.03 or not math.isclose(top, below, rel_tol=0.15):
        return None
    return tabletop * height / (height + top)
