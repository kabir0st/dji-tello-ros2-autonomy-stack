"""
How high the drone is above the floor, and how fast to climb to stay at its height. No ROS code.

The Tello measures down to whatever is below it, so over a pot it reads short, and the Tello
itself climbs. A jump in that reading is the edge of a thing on the floor, not a move of the
drone: it goes into self.thing. The floor is the farthest surface, so self.thing is never below 0.
"""
import math

from navigation.utils import KP_Z, limit, MARGIN

STEP = 0.07          # m: a change this much off from the climb is an edge
TOO_LOW = MARGIN     # m above whatever is below: never go lower
FARTHEST = 5.0       # m: the Tello sends nonsense above this when it sees no floor
NEAREST = 0.10       # m: it never reads less, also when something covers the sensor
MIN_CLIMB = 0.1      # m/s


class Altitude:

    def __init__(self):
        self.down = None        # m to whatever is below
        self.thing = 0.0        # m, the height of the thing below
        self.covered_for = 0    # readings in a row that say nothing

    def see_down(self, distance, climbed=0.0):
        """Take a reading, and how far the drone climbed since the last one, by its own speed."""
        if distance > FARTHEST:
            return
        self.covered_for = self.covered_for + 1 if distance <= NEAREST else 0
        if self.down is not None:
            jump = distance - self.down - climbed
            if abs(jump) > STEP:
                thing = self.thing - jump
                self.thing = thing if thing > STEP else 0.0
        self.down = distance

    def height(self):
        """Return the height above the floor in m, or None before the first reading."""
        return None if self.down is None else self.down + self.thing

    def covered(self):
        """
        Return whether the sensor read nothing for 1 s: the height is not known then.

        On the floor it reads the same, but then nothing has come between it and the floor.
        """
        return self.covered_for > 10 and self.thing > 0

    def climb(self, altitude):
        """Return the speed up (+) or down (-) to get to this altitude."""
        height = self.height()
        if height is None or abs(altitude - height) < STEP / 2:
            return 0.0
        if altitude < height and self.down < TOO_LOW:
            return 0.0
        speed = limit(KP_Z * (altitude - height))
        return math.copysign(max(abs(speed), MIN_CLIMB), speed)
