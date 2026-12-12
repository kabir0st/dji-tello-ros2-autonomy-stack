import math

import numpy as np

# m: how close counts as there. The Tello is not precise, so everything uses this one margin
MARGIN = 0.10
DT = 0.1
# s to wait after a Tello command: 
# drone steady so late video can caught up
WAIT_FOR = 0.5
SEARCH_STEP_DEG = 30
# a leg sighting counts only if yaw moved less than STEADY_DEG in the STEADY_S before it
# (the drone was holding still, so the video delay does not matter)
STEADY_S = 0.5
STEADY_DEG = 2
KP = 0.3
KP_SIDE = 0.7
KP_YAW = 1.8
KP_Z = 0.5
# for breaking
KB = 1.0
MAX_SPEED = 0.2

# this is just assumption
CAMERA_TILT = math.radians(12)


class Stop(Exception):
    """n was pressed: stop the mission, the drone hovers."""


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotate(xy, angle):
    # ⎡x_map⎤   ⎡cos θ  −sin θ⎤ ⎡vx⎤
    # ⎣y_map⎦ = ⎣sin θ   cos θ⎦ ⎣vy⎦
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def camera_to_body(t, tilt):
    # taking the camera tilt angle and rotating whole view by it
    c, s = math.cos(tilt), math.sin(tilt)
    return np.array([c * t[2] - s * t[1], -t[0], -s * t[2] - c * t[1]])


def limit(speed):
    return max(-MAX_SPEED, min(MAX_SPEED, speed))

