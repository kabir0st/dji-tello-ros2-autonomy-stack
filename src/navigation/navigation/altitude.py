"""
How high the drone is above the floor, and how fast to climb to stay at its height. No ROS code.

The Tello measures down to whatever is below it, so over a pot it reads short, and the Tello
itself climbs. A jump in that reading is the edge of a thing on the floor, not a move of the
drone: it goes into self.thing. The floor is the farthest surface, so self.thing is never below 0.
"""
import math
import time

from navigation.utils import KP_Z, limit, MIN_SPEED

STEP = 0.07          # m: a change this much off from the climb is an edge
TOO_LOW = 0.20       # m above whatever is below: never go lower
FARTHEST = 5.0       # m: the Tello sends nonsense above this when it sees no floor


class Altitude:

    def __init__(self):
        self.down = None        # m to whatever is below
        self.thing = 0.0        # m, the height of the thing below
        self.up = 0.0           # its sign: whether the Tello's climb speed is + when it climbs
        self.top = 0.0          # m, the height worked out from the tabletop
        self.top_time = 0.0

    def see_down(self, distance, climbed=0.0):
        """
        Take a reading, and how far the drone climbed since the last one, by the Tello's speed.

        Nobody has checked which sign the Tello gives that speed. The way down after the take-off
        shows it: there the reading changes with the climb or against it.
        """
        if distance > FARTHEST:
            return
        jump = distance - self.down if self.down is not None else 0.0
        if abs(jump) < STEP:
            self.up += jump * climbed
        jump -= math.copysign(1, self.up) * climbed
        if abs(jump) > STEP:
            thing = self.thing - jump
            self.thing = thing if thing > STEP else 0.0
        self.down = distance

    def see_top(self, height):
        """Take the height the pictures give from the tabletop above. Only under the table."""
        self.top, self.top_time = height, time.time()

    def height(self):
        """
        Return the height above the floor in m, or None before the first reading.

        When the tabletop is clearly closer than it should be, believe the tabletop.
        """
        if self.down is None:
            return None
        height = self.down + self.thing
        if time.time() - self.top_time < 1.0 and self.top > height + STEP:
            return self.top
        return height

    def climb(self, altitude):
        """Return the speed up (+) or down (-) to get to this altitude."""
        height = self.height()
        if height is None or abs(altitude - height) < STEP / 2:
            return 0.0
        if altitude < height and self.down < TOO_LOW:
            return 0.0
        speed = limit(KP_Z * (altitude - height))
        return math.copysign(max(abs(speed), MIN_SPEED), speed)
