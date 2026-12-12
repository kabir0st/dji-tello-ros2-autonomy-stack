"""
Top-down debug picture of the take-off frame. No ROS code. It is only for looking at: nothing
flies from it.

Take-off x (the way the nose pointed) is up and y (left) is left, at 100 px per metre, with the
take-off spot in the centre.
"""
import math

import cv2
from navigation.site import place
import numpy as np

SIZE = 600       # px, the picture is square
SCALE = 100      # px per metre
GRID = 0.1       # m between grid lines
FONT = cv2.FONT_HERSHEY_SIMPLEX


def px(xy):
    """Return the pixel (column, row) of a take-off frame point (x forward, y left)."""
    return (int(round(SIZE / 2 - xy[1] * SCALE)), int(round(SIZE / 2 - xy[0] * SCALE)))


def draw(site, pos, heading, table=None, seen=(), text=''):
    """
    Draw the drone, the legs seen and, once found, the table.

    table is T = (x, y, heading) from the Localizer, seen the leg points it was fitted to.
    """
    img = np.full((SIZE, SIZE, 3), 30, np.uint8)
    n = int(SIZE / 2 / (GRID * SCALE))
    for k in range(-n, n + 1):
        v = int(SIZE / 2 + k * GRID * SCALE)
        colour = (90, 90, 90) if k == 0 else (55, 55, 55)
        cv2.line(img, (v, 0), (v, SIZE), colour, 1)
        cv2.line(img, (0, v), (SIZE, v), colour, 1)

    hx, hy = px((0.0, 0.0))
    cv2.rectangle(img, (hx - 6, hy - 6), (hx + 6, hy + 6), (255, 255, 255), 1)   # home

    if table is not None:
        outline = np.array([px(p) for p in place(table, site.corners())], np.int32)
        cv2.polylines(img, [outline], True, (200, 200, 200), 1)
        for p in place(table, site.waypoints()):
            cv2.circle(img, px(p), 2, (255, 160, 0), -1)
        for name, p in zip(site.leg_names, place(table, site.legs)):
            cv2.circle(img, px(p), 5, (60, 60, 255), -1)
            cv2.putText(img, name, (px(p)[0] + 8, px(p)[1] - 8), FONT, 0.5, (60, 60, 255), 1)

    for p in seen:
        cv2.circle(img, px(p), 7, (0, 255, 255), 1)

    nose = np.asarray(pos) + 0.25 * np.array([math.cos(heading), math.sin(heading)])
    cv2.circle(img, px(pos), 6, (0, 220, 0), -1)
    cv2.line(img, px(pos), px(nose), (0, 220, 0), 2)

    cv2.putText(img, text, (10, 20), FONT, 0.45, (255, 255, 255), 1)
    cv2.putText(img, f'grid {GRID} m | yellow: seen | red: legs placed', (10, SIZE - 10),
                FONT, 0.45, (160, 160, 160), 1)
    return img
