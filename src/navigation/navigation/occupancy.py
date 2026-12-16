"""
The occupancy grid: where things are at flying height, and the way around them. No ROS code.

A cell gets 2 points for a picture that saw something in it and loses 1 for a picture that saw
through it. Out of view it keeps its points, so the drone remembers what it has passed.
"""
import heapq
import math

import cv2
from navigation.utils import MARGIN
import numpy as np

CELL = 0.10          # m
SIZE = 100           # cells: 10 x 10 m with the take-off spot in the middle
OCCUPIED = 3         # points: two pictures saw something in it
LOOKED = 2           # pictures before a place counts as looked at
DRONE = 0.10         # m from its middle to the tips of the propellers
AHEAD = 0.6          # m of its way that must have been looked at: it stops in 0.2 m
TIGHT = DRONE + MARGIN      # m from the middle of a thing to that of the drone: never closer
SAFE = TIGHT + 0.08  # the same from its side (half a leg, half a cell): closer only if it must
WIDE = SAFE + 0.15   # the room it takes where there is some: it overshoots when it stops


class Occupancy:

    def __init__(self, legs=()):
        self.seen = np.zeros((SIZE, SIZE), np.int8)
        self.looked = np.zeros((SIZE, SIZE), int)        # pictures it was in, not hidden
        self.legs = np.reshape(legs, (-1, 2))            # the table's legs: there for good
        ij = np.stack(np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing='ij'), axis=-1)
        self.centres = (ij - SIZE / 2 + 0.5) * CELL       # the map point in the middle of a cell
        self.update()

    def cells(self, points):
        """Return the (row, column) of map points; the edge cell for points off the grid."""
        index = np.floor(np.asarray(points) / CELL + SIZE / 2).astype(int)
        return np.clip(index, 0, SIZE - 1)

    def occupied(self):
        """Return the map points of the cells with something in them."""
        return self.centres[self.seen >= OCCUPIED]

    def update(self):
        """Work out how far each cell is from the nearest thing or leg."""
        free = (self.seen < OCCUPIED).astype(np.uint8)
        self.far = np.full((SIZE, SIZE), 99.0)
        if not free.all():
            self.far = cv2.distanceTransform(free, cv2.DIST_L2, 5) * CELL
        self.clear = np.minimum(self.far, self.to_legs(self.centres))

    def to_legs(self, points):
        if len(self.legs) == 0:
            return np.full(np.shape(points)[:-1], 99.0)
        return np.linalg.norm(points[..., None, :] - self.legs, axis=-1).min(axis=-1)

    def see(self, pose, bearings, ranges, farthest):
        """
        Mark what one picture shows: the distance to the nearest thing in each direction.

        A range of inf: nothing there up to farthest.
        """
        x, y, heading = pose
        hit = np.isfinite(ranges)
        way = heading + bearings[hit]
        way = np.stack([np.cos(way), np.sin(way)], axis=-1)
        front = (x, y) + ranges[hit, None] * way
        things = np.concatenate([front, front + CELL * way])     # only its front is in the picture
        things = things[self.to_legs(things) > SAFE]        # the legs are on the map already
        rows, columns = self.cells(things).T

        away = self.centres - (x, y)
        distance = np.hypot(away[..., 0], away[..., 1])
        bearing = np.arctan2(away[..., 1], away[..., 0]) - heading
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        # how far it is free: no farther than the rays next to it, as the heading is a bit off, and
        # 15 % less than measured. Or a thin pole would be wiped off the map by a look past it
        view = np.pad(np.where(hit, ranges, farthest), 2, mode='edge')
        view = np.min([view[k:k + len(bearings)] for k in range(5)], axis=0)
        view = np.interp(bearing, bearings, view, left=0, right=0)
        self.looked += (distance < 0.3) | (distance < view)
        through = (distance > 0.3) & (distance < 0.85 * view)
        through[rows, columns] = False

        seen = self.seen - through
        seen[rows, columns] += 2        # once per picture, however many rays end in the cell
        self.seen = np.clip(seen, 0, 8).astype(np.int8)
        self.update()

    def clearance(self, points):
        """Return how far map points are from the nearest thing or leg."""
        points = np.asarray(points, dtype=float)
        rows, columns = self.cells(points).T
        return np.minimum(self.far[rows, columns], self.to_legs(points))

    def free_spot(self, point, room=SAFE):
        """Return point if it has this much room, else the closest spot that has, else None."""
        if self.clearance([point])[0] >= room:
            return point
        distance = np.linalg.norm(self.centres - point, axis=-1)
        distance[self.clear < room] = 99
        best = np.unravel_index(distance.argmin(), distance.shape)
        return self.centres[best] if distance[best] < 0.5 else None

    def next_step(self, at, goal):
        """
        Return the point to aim at now on the way from at to goal.

        It is goal itself if the line to it is free, else a point on the way around. None: no way.
        """
        if self.blocked(at, goal) is None:
            return goal
        path = self.path(tuple(self.cells(at).tolist()), tuple(self.cells(goal).tolist()))
        if path is None:
            return None
        points = [*(self.centres[cell] for cell in path[2:-1]), goal]
        # cut the corners only where that leaves as much room as the path. Else: just the next one
        room = np.minimum.accumulate(self.clearance(points)) - 0.02
        return next((p for p, r in zip(points[::-1], room[::-1])
                     if self.blocked(at, p, max(SAFE, min(WIDE, r))) is None), points[0])

    def ahead(self, a, b):
        """Return the (rows, columns) of the first AHEAD m of the line from a to b."""
        b = a + np.subtract(b, a) * min(1, AHEAD / max(0.01, math.dist(a, b)))
        return tuple(self.cells(np.linspace(a, b, 20)).T)

    def looked_at(self, a, b):
        """Return whether enough pictures show that part: a thing in it would be on the map."""
        return (self.looked[self.ahead(a, b)] >= LOOKED).all()

    def trust(self, a, b):
        """Take that part as looked at, even if a part of it stayed hidden."""
        self.looked[self.ahead(a, b)] = LOOKED

    def blocked(self, a, b, room=WIDE):
        """Return how far along the line from a to b a thing is closer than room, or None."""
        line = np.linspace(a, b, max(2, math.ceil(math.dist(a, b) / 0.05)))
        close = np.flatnonzero(self.clearance(line) < room)
        return math.dist(a, line[close[0]]) if len(close) else None

    def path(self, start, goal):
        """Return the cells of the shortest way from start to goal (A*), or None."""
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
                    continue        # blocked; a drone already inside may only go outward
                # the closer to a thing the dearer, so a tight gap is flown through its middle
                dear = 100 * max(0, SAFE - room) + 5 * max(0, WIDE - room)
                total = cost[cell] + math.hypot(i, j) * (1 + dear)
                if total < cost.get(n, math.inf):
                    cost[n], back[n] = total, cell
                    heapq.heappush(queue, (total + math.dist(n, goal), n))
        return None
