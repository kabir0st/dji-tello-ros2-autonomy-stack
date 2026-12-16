"""
How fast the drone slides sideways without being told to. No ROS code.

The Tello does not know: below 0.1 m/s it reads 0. The floor in the front picture shows it: the
height is known, so each picture point below the horizon is a known place on the floor, and all of
them move the same way. This corrects the place on the map and never steers itself, so somebody
walking through the picture can put the place off by FASTEST at most, until the next leg is seen.
"""
import cv2
from navigation.utils import camera_to_body, rotate, wrap
import numpy as np

EVERY = 0.2      # s between two pictures
CLOSE = 0.02     # m: floor points that moved this much alike agree
AGREE = 0.7      # the part of the points that must agree, else something else moves in the picture
GAIN = 0.5       # the part of a new measurement that is taken over: one picture is not precise
FADE = 0.8       # the same for the old speed when a picture cannot tell
FASTEST = 0.1    # m/s: it never slid faster, so a wrong measurement does little harm
TOP = 420        # px: the floor is below this row


class Slide:

    def __init__(self, camera):
        self.camera = camera
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.points = np.mgrid[30:camera.width:40, TOP + 30:camera.height:30].reshape(2, -1).T
        self.speed = 0.0        # m/s to the left, on top of what the drone was told
        self.last = None        # the last picture, when it was taken, and from where
        self.time = 0.0

    def see(self, gray, time, pose, height):
        """Use a picture and the (x, y, heading) it was taken from, None if it was turning."""
        last, self.time = self.last, time
        self.last = None if pose is None else (gray[TOP:], time, pose)
        extra = self.measure(*last, *self.last, height) if last and self.last else None
        if extra is None:
            self.speed *= FADE
        else:
            self.speed = float(np.clip(self.speed + GAIN * extra, -FASTEST, FASTEST))

    def measure(self, gray0, time0, pose0, gray1, time1, pose1, height):
        """Return how much faster it went left than the map says, None if the points disagree."""
        x, y = self.points.T
        moved = self.flow.calc(gray0, gray1, None)[y - TOP, x]
        before, after = self.floor(self.points), self.floor(self.points + moved)
        left = height * (before - rotate(after, wrap(pose1[2] - pose0[2])))[1]
        slid = np.median(left)
        if np.mean(np.abs(left - slid) < CLOSE) < AGREE:
            return None
        on_map = rotate(np.subtract(pose1[:2], pose0[:2]), -pose0[2])[1]
        return (slid - on_map) / (time1 - time0)

    def floor(self, points):
        """Return where picture points are on the floor, (forward, left), from 1 m above it."""
        x, y = cv2.undistortPoints(points[:, None].astype(float), self.camera.K,
                                   self.camera.dist)[:, 0].T
        ray = camera_to_body((x, y, np.ones(len(x))), self.camera.tilt)
        return ray[:2] / -ray[2]
