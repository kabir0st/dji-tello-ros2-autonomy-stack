import math
from pathlib import Path

from navigation.utils import rotate
import numpy as np
import yaml

CEILING_GAP = 0.3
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
        self.leg_tags = [leg['tag'] for leg in cfg['legs']]   # ArUco id on each leg
        self.tag_size = cfg['tag_size']                       # m, side of a tag's black square
        flight = cfg['flight']
        self.altitude = flight['altitude']
        self.leg_margin = flight['leg_margin']
        self.spacing = flight['spacing']

        high = self.lowest_part - CEILING_GAP
        if not FLOOR_GAP <= self.altitude <= high:
            raise ValueError(f'altitude {self.altitude} m is outside the flight band '
                             f'{FLOOR_GAP:.2f} to {high:.2f} m')

    def corners(self):
        return [(0.0, 0.0), (self.length, 0.0), (self.length, self.width), (0.0, self.width)]

    def waypoints(self):
        cols = math.ceil(self.length / self.spacing - 1e-9)
        rows = math.ceil(self.width / self.spacing - 1e-9)
        dx, dy = self.length / cols, self.width / rows
        points = []
        for r in range(rows):
            order = range(cols) if r % 2 == 0 else reversed(range(cols))
            for c in order:
                p = ((c + 0.5) * dx, (r + 0.5) * dy)
                if self.is_clear(p):
                    points.append(p)
        return points

    def is_clear(self, p):
        return bool(np.all(np.linalg.norm(self.legs - p, axis=1) >= self.leg_margin))

    def is_clear_path(self, a, b, step=0.02):
        n = math.ceil(math.dist(a, b) / step) + 1
        return all(self.is_clear(p) for p in np.linspace(a, b, n))


def place(T, p):
    """Put a point, or an (N, 2) array of points, from table coordinates into the take-off frame.

    T = (x, y, heading): where the table's origin corner is and which way its x axis points, seen
    from the take-off spot.
    """
    return np.array(T[:2], dtype=float) + rotate(np.asarray(p, dtype=float).T, T[2]).T
