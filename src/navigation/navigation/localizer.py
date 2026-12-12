"""
Each picture is used by itself:
- two or more legs in it give the whole of T;
- one leg cannot give the heading, so it keeps the heading and slides the table onto that leg.
So the first fix needs two legs in one picture; after that any one leg corrects the position.
"""
import math

from navigation.site import place
from navigation.utils import rotate, wrap
import numpy as np


class Localizer:

    def __init__(self, site):
        self.site = site
        self.table = None
        self.seen = np.zeros((0, 2))
        self.note = 'no leg seen yet'

    def see(self, sightings):
        """
        Use single frame info {leg number: the leg's (x, y) in the take-off frame}.
        """
        numbers = sorted(sightings)
        if not numbers:
            return
        legs = self.site.legs[numbers]
        self.seen = np.array([sightings[number] for number in numbers])
        if len(numbers) >= 2:
            self.table, rms = fit(legs, self.seen)
            self.note = f'{len(numbers)} legs: fit {rms * 100:.0f} cm'
        elif self.table is None:
            self.note = 'one leg: need two in one picture for the first fix'
        else:
            heading = self.table[2]
            x, y = self.seen[0] - rotate(legs[0], heading)
            self.table = (float(x), float(y), heading)
            self.note = 'one leg: heading kept'

    def pose(self, pos, heading):
        """Return the drone's (x, y, heading) in table coordinates after fix"""
        if self.table is None:
            return None
        x, y = rotate(np.asarray(pos) - self.table[:2], -self.table[2])
        return float(x), float(y), wrap(heading - self.table[2])


def fit(a, b):
    """Return the pose T that best places points a onto points b and the RMS error left."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    p, q = a - ca, b - cb
    heading = math.atan2(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]), np.sum(p * q))
    x, y = cb - rotate(ca, heading)
    T = (float(x), float(y), heading)
    rms = math.sqrt(np.mean(np.sum((place(T, a) - b) ** 2, axis=1)))
    return T, rms
