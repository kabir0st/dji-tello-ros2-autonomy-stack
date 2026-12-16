import math

import numpy as np

# m: the Tello is not precise, so every place on the map (the drone, a waypoint, a leg, a thing,
# a pot) can be this far off. This close to a waypoint counts as there, and the drone keeps this
# much free on each side of it
MARGIN = 0.10
DT = 0.1
# s to wait after a Tello command: 
# drone steady so late video can caught up
WAIT_FOR = 0.5
SEARCH_STEP_DEG = 40
# s to stand still and look for legs after a turn
LOOK_S = 1.0
# s to wait at most for the slow pictures, of pots and things: about 1.2 a second, 0.75 s late
SLOW_LOOK_S = 4.0
# legs in one look that are enough to place the table
MIN_LEGS = 2
# m the place can be off before the drone stops to look at a leg, and before it gives up and lands
UNSURE = 0.15
LOST = 0.25
# m: how far away a leg's tag can be read
TAG_RANGE = 2.0
# deg a leg may be off the nose while the drone flies: the camera sees 27 deg to each side
WATCH_DEG = 18
# s over a pot
HOVER_S = 5.0
# a leg sighting counts only if yaw moved less than STEADY_DEG in the STEADY_S before it
# (the drone was holding still, so the video delay does not matter)
STEADY_S = 0.5
STEADY_DEG = 2
KP = 0.3
KP_SIDE = 0.7
KP_YAW = 1.8
KP_Z = 1.0
# for breaking
KB = 1.0
MAX_SPEED = 0.2
# rad/s
MAX_TURN = 1.0
# m/s forward or sideways: it ignores less. On the flights of 2026-12-14 it did not move when told
# 0.06 forward or 0.12 sideways
MIN_SPEED = 0.18
# m/s it drifts while it hovers, as a random walk. On the same flights it was 3 to 5 cm off after
# 35 to 43 s without a leg: this is twice that
DRIFT = 0.02
# how the drone follows the speed it is told: GAIN of it, after about LAG s. Measured with the leg
# tags on the flights of 2026-12-13. The Tello's own speed is no use: below 0.1 m/s it reads 0
GAIN = 0.85
LAG = 0.4
# s: a move gives up after this and leaves the point out
GO_TO_S = 60.0
# %: the driver lets the drone only hover and land below this
LOW_BATTERY = 20
# m: the Tello reads 0.10 to the floor when it stands on it; below this it is on the ground
GROUND = 0.15

# measured with the leg tags on the flights of 2026-12-13, +- 1 deg
CAMERA_TILT = math.radians(10)


class Stop(Exception):
    """n was pressed: stop the mission, the drone lands."""


class NoTable(RuntimeError):
    """The table was not found: search mode goes on without it, else the drone lands."""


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


def brake(cmd, speed):
    """Push against the motion when the drone flies over 0.1 m/s faster than commanded."""
    too_fast = speed - cmd
    if abs(too_fast) > 0.1 and too_fast * speed > 0:
        cmd = limit(cmd - KB * too_fast)
    return float(cmd)
