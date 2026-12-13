"""
Depth from the front camera, only to see what is in the way. No ROS code.

Depth Anything V2 (small, indoor) gives every pixel a distance. A thing is in the way if it is
CLOSE and in the part of the picture that shows the flying height (BAND). What stays below BAND is
low enough to fly over, what is only above it (the tabletop) is flown under.
"""
import cv2
from navigation.utils import camera_to_body
import numpy as np
import onnxruntime

SIZE = 518                       # px, the model takes a square picture
EVERY = 7                        # use every 7th pixel: 74 x 74 points are plenty
# the part of the picture that counts, from its bottom (0) to its top (1). Tuned on the pictures
# of the flight of 2026-12-13, from 0.50 m up: a pile of cushions 0.35 m tall stays below 0.55 and
# a 0.43 m PC reaches over it; the tabletop, 0.20 m above the drone, is above 0.85
BAND = (0.55, 0.85)
UNDER = 0.05                     # m below the tabletop: what is higher than that is flown under
CLOSE = 1.2                      # m: farther things do not matter yet
NEAR = 0.4                       # m: what is closer reads far too close, so it is put here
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
        from_bottom = 1 - at / SIZE
        self.band = (from_bottom > BAND[0]) & (from_bottom < BAND[1])        # the rows that count

    def picture(self, bgr):
        """Run the model: the distance into the picture at each of the points."""
        rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE)), cv2.COLOR_BGR2RGB) / 255
        image = ((rgb - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)[None]
        return self.model.run(None, {'image': image})[0][0][EVERY // 2::EVERY, EVERY // 2::EVERY]

    def distances(self, depth, pitch, height):
        """
        Return how far away (m, along the floor) each point is, its bearing and m above the drone.

        The model's metres are off by up to 50 %, differently in each picture, so the floor in the
        lower part of the picture is the ruler: its distance follows from the drone's height.
        """
        rays = camera_to_body(self.rays, self.tilt + pitch)
        low = slice(-3 * depth.shape[0] // 10, None)
        scale = np.median(height / np.maximum(-rays[2, low], 0.05) / depth[low])
        scale = np.clip(scale, 0.6, 1.3)        # a thing that hides the floor is no ruler
        forward, left, up = rays * depth * scale
        return np.hypot(forward, left), np.arctan2(left, forward), up

    def things(self, distances, bearings, up, tabletop):
        """
        Return the distance to the nearest thing in the way in each of BEARINGS, or inf.

        tabletop is how far it is above the drone: held too high or tilted, the drone sees the
        edge of the table lower in the picture, inside BAND.
        """
        bins = np.round((bearings - BEARINGS[0]) / (BEARINGS[1] - BEARINGS[0])).astype(int)
        ok = (distances < CLOSE) & (bins >= 0) & (bins < len(BEARINGS)) & self.band[:, None]
        ok &= up < tabletop - UNDER
        ranges = np.full(len(BEARINGS), np.inf)
        np.minimum.at(ranges, bins[ok], distances[ok])
        return np.maximum(ranges, NEAR)
