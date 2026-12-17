"""
Grid map of obstacles at flight height, and the way around them (A*).

A frame that sees something in a cell adds 2 points; a frame that sees past it takes 1 away.
Cells out of view keep their points, so the drone remembers what it has passed.
"""
import heapq
import math

import cv2
from navigation.utils import MARGIN
import numpy as np

CELL = 0.10      # cell size (m)
SIZE = 100       # cells per side: 10 x 10 m, take-off spot in the centre
OCCUPIED = 3     # score at which a cell counts as an obstacle (seen in 2 frames)
LOOKED = 2       # frames a cell must appear in before it counts as checked
DRONE = 0.10     # drone radius: centre to propeller tip (m)
AHEAD = 1        # m of path that must be checked before flying it (it needs ~0.2 m to stop)

# Distance from an obstacle's centre to the drone's centre (m)
TIGHT = DRONE + MARGIN   # hard limit: never closer
SAFE = TIGHT + 0.08      # + half a leg/cell, so a real 10 cm gap; closer only if no other way
WIDE = SAFE + 0.15       # preferred room, extra for overshoot when it stops


class Occupancy:

    def __init__(self, legs=()):
        self.seen = np.zeros((SIZE, SIZE), np.int8)
        self.looked = np.zeros((SIZE, SIZE), int)        # frames each cell was seen in
        self.legs = np.reshape(legs, (-1, 2))            # the table legs: never removed
        ij = np.stack(np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing='ij'), axis=-1)
        self.centres = (ij - SIZE / 2 + 0.5) * CELL       # map point at the centre of each cell
        self.update()

    def cells(self, points):
        """Return the (row, col) of each map point, clamped to the grid edge."""
        index = np.floor(np.asarray(points) / CELL + SIZE / 2).astype(int)
        return np.clip(index, 0, SIZE - 1)

    def occupied(self):
        """Return the centres of the occupied cells."""
        return self.centres[self.seen >= OCCUPIED]

    def update(self):
        """Recompute every cell's distance to the nearest obstacle or leg."""
        free = (self.seen < OCCUPIED).astype(np.uint8)
        self.far = np.full((SIZE, SIZE), 99.0)
        if not free.all():
            self.far = cv2.distanceTransform(free, cv2.DIST_L2, 5) * CELL
        self.clear = np.minimum(self.far, self.to_legs(self.centres))

    def to_legs(self, points):
        """Return each point's distance to the nearest leg (99 m if there are none)."""
        if len(self.legs) == 0:
            return np.full(np.shape(points)[:-1], 99.0)
        return np.linalg.norm(points[..., None, :] - self.legs, axis=-1).min(axis=-1)

    def see(self, pose, bearings, ranges, farthest):
        """
        Add one depth scan to the map.

        ranges[i] is the distance to the nearest thing at bearings[i]; inf means nothing up to
        farthest.
        """
        x, y, heading = pose
        hit = np.isfinite(ranges)
        way = heading + bearings[hit]
        way = np.stack([np.cos(way), np.sin(way)], axis=-1)
        front = (x, y) + ranges[hit, None] * way
        # the camera sees only the front of a thing: mark the cell behind it too
        things = np.concatenate([front, front + CELL * way])
        things = things[self.to_legs(things) > SAFE]  # skip the legs: already on the map
        rows, columns = self.cells(things).T

        away = self.centres - (x, y)
        distance = np.hypot(away[..., 0], away[..., 1])
        bearing = np.arctan2(away[..., 1], away[..., 0]) - heading
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        # Free space along each ray: the shortest of it and its 2 neighbours each side (the
        # heading may be a bit off), minus 15 %. Or one look past a thin pole would erase it.
        view = np.pad(np.where(hit, ranges, farthest), 2, mode='edge')
        view = np.min([view[k:k + len(bearings)] for k in range(5)], axis=0)
        view = np.interp(bearing, bearings, view, left=0, right=0)
        self.looked += (distance < 0.3) | (distance < view)
        through = (distance > 0.3) & (distance < 0.85 * view)
        through[rows, columns] = False

        seen = self.seen - through
        seen[rows, columns] += 2        # once per frame, however many rays hit the cell
        self.seen = np.clip(seen, 0, 8).astype(np.int8)
        self.update()

    def clearance(self, points):
        """Return each point's distance to the nearest obstacle or leg."""
        points = np.asarray(points, dtype=float)
        rows, columns = self.cells(points).T
        return np.minimum(self.far[rows, columns], self.to_legs(points))

    def free_spot(self, point, room=SAFE):
        """Return point, or the nearest spot within 0.5 m with that much room, or None."""
        if self.clearance([point])[0] >= room:
            return point
        distance = np.linalg.norm(self.centres - point, axis=-1)
        distance[self.clear < room] = 99
        best = np.unravel_index(distance.argmin(), distance.shape)
        return self.centres[best] if distance[best] < 0.5 else None

    def next_step(self, at, goal):
        """
        Return where to aim now on the way from at to goal.

        The goal itself if the straight line is clear, else a point on the A* path. None: no way.
        """
        if self.blocked(at, goal) is None:
            return goal
        path = self.path(tuple(self.cells(at).tolist()), tuple(self.cells(goal).tolist()))
        if path is None:
            return None
        points = [*(self.centres[cell] for cell in path[2:-1]), goal]
        # aim at the farthest path point reachable in a straight line with as much room as the
        # path itself; if none, the next one
        room = np.minimum.accumulate(self.clearance(points)) - 0.02
        return next((p for p, r in zip(points[::-1], room[::-1])
                     if self.blocked(at, p, max(SAFE, min(WIDE, r))) is None), points[0])

    def ahead(self, a, b):
        """Return the (rows, cols) of the first AHEAD m of the line from a to b."""
        b = a + np.subtract(b, a) * min(1, AHEAD / max(0.01, math.dist(a, b)))
        return tuple(self.cells(np.linspace(a, b, 20)).T)

    def looked_at(self, a, b):
        """Return whether every cell of that stretch was seen in enough frames."""
        return (self.looked[self.ahead(a, b)] >= LOOKED).all()

    def trust(self, a, b):
        """Mark that stretch as looked at, even if part of it was hidden."""
        self.looked[self.ahead(a, b)] = LOOKED

    def blocked(self, a, b, room=WIDE):
        """Return the distance along a->b to the first spot with less than room, or None."""
        line = np.linspace(a, b, max(2, math.ceil(math.dist(a, b) / 0.05)))
        close = np.flatnonzero(self.clearance(line) < room)
        return math.dist(a, line[close[0]]) if len(close) else None

    def path(self, start, goal):
        """Return the cells of the shortest path from start to goal (A*), or None."""
        clear = self.clear.tolist()
        cost, back, queue = {start: 0.0}, {start: None}, [(0.0, start)]
        while queue:
            _, cell = heapq.heappop(queue)
            if cell == goal:
                path = []
                while cell is not None:
                    path.append(cell)
                    cell = back[cell]
                return path[::-1]
            for i, j in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                n = (cell[0] + i, cell[1] + j)
                if not (0 <= n[0] < SIZE and 0 <= n[1] < SIZE):
                    continue
                room = clear[n[0]][n[1]]
                if room < TIGHT and room <= clear[cell[0]][cell[1]]:
                    continue        # too close; if already too close, only moving away is allowed
                # cost rises near things, so it flies through the middle of a gap
                dear = 100 * max(0, SAFE - room) + 5 * max(0, WIDE - room)
                total = cost[cell] + math.hypot(i, j) * (1 + dear)
                if total < cost.get(n, math.inf):
                    cost[n], back[n] = total, cell
                    heapq.heappush(queue, (total + math.dist(n, goal), n))
        return None
