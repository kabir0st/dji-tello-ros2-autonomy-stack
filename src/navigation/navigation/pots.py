"""
Find plant pots in the front picture, where they stand and how tall they are. No ROS code.

YOLOX (small) knows 80 everyday things; number 58 is "potted plant". A pot stands on the floor, so
the bottom of its box and the drone's height give its distance.
"""
import math

import cv2
from navigation.depth import load
from navigation.utils import camera_to_body
import numpy as np

SIZE = 640
POTTED_PLANT = 58
SURE = 0.4               # score a detection needs
FARTHEST = 4.0           # m: from the take-off spot to the far end of the table


class PotDetector:

    def __init__(self, path, camera):
        self.model = load(path)
        self.camera = camera
        # the model answers in steps from the corners of three grids laid over the picture
        sizes = [(SIZE // step, step) for step in (8, 16, 32)]
        self.corners = np.concatenate([
            np.stack(np.meshgrid(np.arange(n), np.arange(n)), axis=-1).reshape(-1, 2)
            for n, _ in sizes])
        self.steps = np.concatenate([np.full((n * n, 1), step) for n, step in sizes])

    def boxes(self, bgr):
        """Return the (left, top, right, bottom) of each pot in the picture, in px."""
        shrink = SIZE / max(bgr.shape[:2])
        small = cv2.resize(bgr, None, fx=shrink, fy=shrink)
        image = np.full((SIZE, SIZE, 3), 114, np.float32)
        image[:small.shape[0], :small.shape[1]] = small
        out = self.model.run(None, {'images': image.transpose(2, 0, 1)[None]})[0][0]
        score = out[:, 4] * out[:, 5 + POTTED_PLANT]
        good = score > SURE
        centre = ((out[:, :2] + self.corners) * self.steps)[good]
        size = (np.exp(out[:, 2:4]) * self.steps)[good]
        boxes = np.hstack([centre - size / 2, size])
        best = cv2.dnn.NMSBoxes(boxes.tolist(), score[good].tolist(), SURE, 0.45)
        return [np.array([x, y, x + w, y + h]) / shrink
                for x, y, w, h in boxes[np.array(best, dtype=int).ravel()]]

    def find(self, bgr, pitch, height):
        """Return (bearing, distance, height of its top, box) of each pot with its foot in view."""
        pots = []
        for box in self.boxes(bgr):
            left, top, right, bottom = box
            if bottom > self.camera.height - 5:
                continue        # cut off: the foot is below the picture
            middle = (left + right) / 2
            (forward, side, up), above = self.rays([(middle, bottom), (middle, top)], pitch)
            if up > -0.05:
                continue        # not on the floor
            metres = height / -up      # how much longer the ray is when it reaches the floor
            # the ray ends at the front of the pot; its middle is half a pot farther
            half = min(0.15, (right - left) / 2 * metres / self.camera.K[0, 0])
            distance = metres * math.hypot(forward, side) + half
            if distance < FARTHEST:
                high = height + distance * above[2] / math.hypot(above[0], above[1])
                pots.append((math.atan2(side, forward), distance, high, box))
        return pots

    def rays(self, pixels, pitch):
        """Return the way each pixel looks, as (forward, left, up)."""
        flat = cv2.undistortPoints(np.array(pixels), self.camera.K, self.camera.dist)
        return [camera_to_body(np.array([x, y, 1.0]), self.camera.tilt + pitch)
                for x, y in flat.reshape(-1, 2)]
