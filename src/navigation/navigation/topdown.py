"""
Top-down debug picture of the map. No ROS code. It is only for looking at: nothing flies from it.

Map x (the way the nose pointed at take-off) is up and y (left) is left, at 100 px per metre, with
the take-off spot in the centre. The grey squares are the 10 cm cells of the occupancy grid.
"""
import math

import cv2
from navigation.occupancy import CELL
import numpy as np

SIZE = 1000       # px, the picture is square
SCALE = 100      # px per metre
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, RED, GREEN = (255, 255, 255), (160, 160, 160), (60, 60, 255), (0, 220, 0)
BLUE, MAGENTA, YELLOW, ORANGE = (255, 160, 0), (255, 0, 255), (0, 255, 255), (0, 140, 255)


def px(xy):
    """Return the pixel (column, row) of a map point (x forward, y left)."""
    return (int(round(SIZE / 2 - xy[1] * SCALE)), int(round(SIZE / 2 - xy[0] * SCALE)))


def draw(mission):
    """Draw what the Mission node knows: things, table, way and drone."""
    place = mission.localizer
    img = np.full((SIZE, SIZE, 3), 30, np.uint8)
    for at in range(0, SIZE, int(CELL * SCALE)):
        cv2.line(img, (at, 0), (at, SIZE), (45, 45, 45), 1)
        cv2.line(img, (0, at), (SIZE, at), (45, 45, 45), 1)

    def mark(point, shape, colour, name):
        u, v = px(point)
        cv2.drawMarker(img, (u, v), colour, shape, 14, 1)
        cv2.putText(img, name, (u + 10, v + 4), FONT, 0.4, colour, 1)

    for cell in mission.grid.occupied():
        cv2.rectangle(img, px(cell + CELL / 2), px(cell - CELL / 2), ORANGE, -1)
    if len(mission.trail) > 1:
        cv2.polylines(img, [np.array([px(p) for p in mission.trail])], False, (0, 150, 0), 1)
    if place.table is None:
        for points in list(place.sightings.values()):
            cv2.circle(img, px(points[-1]), 7, YELLOW, 1)
    else:
        corners = np.array([px(p) for p in place.on_map(mission.site.corners())])
        cv2.polylines(img, [corners], True, (200, 200, 200), 1)
        for name, leg in zip(mission.site.leg_names, place.legs):
            mark(leg, cv2.MARKER_TILTED_CROSS, RED, name)
    for start, end in mission.lanes:
        cv2.line(img, px(start), px(end), BLUE, 1)
    for number, stop in enumerate((end for lane in mission.lanes for end in lane), 1):
        cv2.putText(img, str(number), px(stop), FONT, 0.35, BLUE, 1)
    for point in mission.reached:
        cv2.circle(img, px(point), 3, GREEN, -1)
    mark((0, 0), cv2.MARKER_SQUARE, WHITE, 'home')
    if mission.gate is not None:
        mark(mission.gate, cv2.MARKER_DIAMOND, MAGENTA, 'gate')
    for number, pot in enumerate(mission.pots, 1):
        if pot.sure():
            mark(pot.point, cv2.MARKER_STAR, GREEN if pot.visited else YELLOW, f'pot {number}')

    x, y, heading = place.x
    if mission.target is not None:
        cv2.line(img, px((x, y)), px(mission.target), YELLOW, 1)
    nose = (x + 0.25 * math.cos(heading), y + 0.25 * math.sin(heading))
    cv2.circle(img, px((x, y)), 6, GREEN, -1)
    cv2.line(img, px((x, y)), px(nose), GREEN, 2)
    cv2.circle(img, px((x, y)), int(2 * place.unsure() * SCALE), GREEN, 1)    # 95 % sure

    lines = [f'{"DRY RUN | " if mission.dry else ""}{mission.status}',
             f'x {x:+.2f} y {y:+.2f} m, {math.degrees(heading):+.0f} deg, '
             f'+-{place.unsure() * 100:.0f} cm | height {mission.altitude.height() or 0:.2f} m']
    if not mission.sees_things():
        lines.append('NO DEPTH: things in the way are not seen')
    for row, line in enumerate(lines):
        cv2.putText(img, line, (10, 20 + 18 * row), FONT, 0.45, WHITE, 1)
    cv2.putText(img, 'orange: in the way | red: legs | blue: lanes | green: drone, way flown',
                (10, SIZE - 10), FONT, 0.4, GREY, 1)
    return img
