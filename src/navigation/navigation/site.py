import math
from pathlib import Path

from navigation.utils import rotate
import numpy as np
import yaml

FLOOR_GAP = 0.3


class Site:

    def __init__(self, path):
        cfg = yaml.safe_load(Path(path).read_text())
        panel = cfg['panel']
        self.length = panel['length']
        self.width = panel['width']
        self.clearance = panel['clearance']
        self.lowest_part = panel['lowest_part']
        self.leg_names = [leg['name'] for leg in cfg['legs']]
        self.legs = np.array([[leg['x'], leg['y']] for leg in cfg['legs']], dtype=float)
        # {ArUco id: (name of its leg, side of its black square in m)}
        self.tags = {tag: (leg['name'], size)
                     for leg in cfg['legs'] for tag, size in leg['tags'].items()}
        flight = cfg['flight']
        self.altitude = self.lowest_part - flight['below_top']
        self.lanes = flight['lanes']
        self.gate_out = flight['gate_out']
        self.turn_before = flight['turn_before']

        if (self.legs < 0).any() or (self.legs > (self.length, self.width)).any():
            raise ValueError('site.yaml: a leg is outside the panel, are length (x) and width (y) '
                             'the wrong way around?')
        if self.altitude < FLOOR_GAP:
            raise ValueError(f'the table is too low: the flight height would be only '
                             f'{self.altitude:.2f} m')

    def corners(self):
        return [(0.0, 0.0), (self.length, 0.0), (self.length, self.width), (0.0, self.width)]

    def path(self, p):
        """
        Return the 4 points to fly: in, the far end, the far end of the last lane, and out.

        The drone goes in and out through the table side closest to p. The lanes run from there
        to the other side, with as much room next to them as between them. The first lane is the
        one closest to p. With one lane it flies to the far end and back over the middle.
        """
        corners = np.array(self.corners())
        sides = zip(corners, np.roll(corners, -1, axis=0))
        a, b = min(sides, key=lambda side: math.dist(np.mean(side, axis=0), p))
        across = rotate(b - a, math.pi / 2) / math.dist(a, b)       # 1 m into the table
        depth = abs(across @ (self.length, self.width))
        lanes = [a + (b - a) * n / (self.lanes + 1) for n in range(1, self.lanes + 1)]
        lanes.sort(key=lambda lane: math.dist(lane, p))
        out, end = -self.gate_out * across, (depth - self.turn_before) * across
        return np.array([lanes[0] + out, lanes[0] + end, lanes[-1] + end, lanes[-1] + out])


def place(T, p):
    """Put a point, or an (N, 2) array of points, from table coordinates into the take-off frame.

    T = (x, y, heading): where the table's origin corner is and which way its x axis points, seen
    from the take-off spot.
    """
    return np.array(T[:2], dtype=float) + rotate(np.asarray(p, dtype=float).T, T[2]).T
