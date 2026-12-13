"""
Where the drone is on the map, and how sure that is. A small Kalman filter, no ROS code.

The map starts at the take-off spot: x is the way the nose pointed there, y is left. The Tello's
speed moves the drone on it, and the uncertainty grows with every move. Once the table is placed
its legs stay fixed on the map, and each leg seen pulls the drone back to the right place.
"""
import math

from navigation.site import place
from navigation.utils import rotate, wrap
import numpy as np

# the Tello's speed can be this much wrong: it comes in 0.1 m/s steps, so 0.14 reads as 0.1
SPEED_ERROR = 0.25


class Localizer:

    def __init__(self, site):
        self.site = site
        self.x = np.zeros(3)            # x, y, heading of the drone on the map
        self.P = np.zeros((3, 3))       # how unsure each of them is (covariance)
        self.table = None               # (x, y, heading) of the table's corner on the map
        self.legs = np.zeros((0, 2))    # the legs on the map, once the table is placed
        self.sightings = {}             # {leg number: points it was seen at} until then
        self.used = 0                   # legs seen since then

    def move(self, speed, turn, dt, unknown=0.04):
        """Move by the Tello's speed (forward, left) and turn; unknown is m/s it cannot see."""
        heading = wrap(self.x[2] + turn)
        step = rotate(speed, heading) * dt
        self.x = np.array([*(self.x[:2] + step), heading])
        F = np.array([[1, 0, -step[1]], [0, 1, step[0]], [0, 0, 1]])
        drift = dt * (unknown ** 2 + (SPEED_ERROR * np.linalg.norm(speed)) ** 2)
        self.P = F @ self.P @ F.T + np.diag([drift, drift, dt * math.radians(0.5) ** 2])

    def see(self, number, distance, bearing):
        """Use one leg in one picture."""
        if self.table is None:
            way = self.x[2] + bearing
            point = self.x[:2] + distance * np.array([math.cos(way), math.sin(way)])
            self.sightings.setdefault(number, []).append(point)
            return
        to_leg = self.legs[number] - self.x[:2]
        d = np.linalg.norm(to_leg)
        H = np.array([[-to_leg[0] / d, -to_leg[1] / d, 0],
                      [to_leg[1] / d ** 2, -to_leg[0] / d ** 2, -1]])
        R = np.diag([0.03 + 0.04 * distance, math.radians(2.5)]) ** 2
        error = np.array([distance - d,
                          wrap(bearing - math.atan2(to_leg[1], to_leg[0]) + self.x[2])])
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        x = self.x + K @ error
        self.x = np.array([x[0], x[1], wrap(x[2])])
        self.P = (np.eye(3) - K @ H) @ self.P
        self.used += 1

    def place_table(self):
        """Put the table on the map where its legs were seen. Return the fit error in m."""
        numbers = sorted(self.sightings)
        seen = [np.median(self.sightings[number], axis=0) for number in numbers]
        table, rms = fit(self.site.legs[numbers], seen)
        self.legs = place(table, self.site.legs)
        # the fit is not exact: let the next sightings move the drone, mostly its heading
        self.P = self.P + np.diag([0.05, 0.05, math.radians(8)]) ** 2
        self.table = table
        return rms

    def unsure(self):
        """Return how many m the place can be off (one standard deviation, the worst way)."""
        return math.sqrt(np.linalg.eigvalsh(self.P[:2, :2])[-1])

    def on_map(self, p):
        """Turn a point, or an (N, 2) array of points, from table coordinates into the map."""
        return place(self.table, p)

    def under_table(self):
        if self.table is None:
            return False
        x, y = rotate(self.x[:2] - self.table[:2], -self.table[2])
        return 0 < x < self.site.length and 0 < y < self.site.width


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
