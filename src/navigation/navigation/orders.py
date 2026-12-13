"""
What the drone is told to do right now, in words and as a picture. No ROS code.

In a dry run you are the drone: do what the picture says. In flight it shows what it is doing.
"""
import math

import cv2
from navigation.utils import MARGIN
import numpy as np

WIDTH, HEIGHT = 640, 480
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, GREEN, YELLOW, RED = ((255, 255, 255), (160, 160, 160), (0, 220, 0), (0, 255, 255),
                                   (80, 80, 255))
AROUND = ('ahead', 'ahead left', 'left', 'back left', 'behind', 'back right', 'right',
          'ahead right')


def words(order):
    """Return the order as words: first turn, then move, as the drone does it."""
    if order is None:
        return ''
    _, forward, left, up, turn = order
    found = []
    if abs(up) > MARGIN / 2:
        found.append(f'{"UP" if up > 0 else "DOWN"} {abs(up):.2f} m')
    if abs(turn) > math.radians(15):
        found.append(f'TURN {"LEFT" if turn > 0 else "RIGHT"} {abs(math.degrees(turn)):.0f} deg')
    else:
        if abs(forward) > MARGIN / 2:
            found.append(f'{"FORWARD" if forward > 0 else "BACK"} {abs(forward):.2f} m')
        if abs(left) > MARGIN / 2:
            found.append(f'{"LEFT" if left > 0 else "RIGHT"} {abs(left):.2f} m')
    return ' + '.join(found) or 'STAY'


def around(what, distance, bearing, side):
    """Say what is in the way, where it is from the nose, and which way to go around it."""
    where = AROUND[round(bearing / math.radians(45)) % 8]
    way = 'left' if side > 0 else 'right'
    return f'{what} {distance:.1f} m {where}: go around it on the {way}'


def draw(mission):
    """Draw the order as an arrow (up = the way the nose points), with the reason below it."""
    img = np.full((HEIGHT, WIDTH, 3), 30, np.uint8)

    def write(text, row, size=0.6, colour=WHITE):
        width = cv2.getTextSize(text, FONT, size, 2)[0][0]
        size *= min(1, (WIDTH - 20) / max(1, width))
        width = cv2.getTextSize(text, FONT, size, 2)[0][0]
        cv2.putText(img, text, ((WIDTH - width) // 2, row), FONT, size, colour, 2)

    order = mission.order
    write('DRY RUN: do this by hand' if mission.dry else 'sent to the drone', 60, 0.6, GREY)
    write(mission.status, 455, 0.6, GREY)
    if order is None:
        return img
    cmd, forward, left, _, turn = order
    centre = np.array([WIDTH // 2, 235])
    cv2.circle(img, centre.tolist(), 10, GREEN, -1)
    if abs(turn) > math.radians(15):
        # the arc starts at the nose (up) and goes the way and as far as to turn
        way = -math.pi / 2 - np.linspace(0, turn, 30)
        arc = (centre + 85 * np.stack([np.cos(way), np.sin(way)], axis=-1)).astype(int)
        cv2.polylines(img, [arc[:-5]], False, YELLOW, 8)
        cv2.arrowedLine(img, arc[-6].tolist(), arc[-1].tolist(), YELLOW, 8, tipLength=1.0)
    elif math.hypot(forward, left) > MARGIN / 2:
        tip = centre + np.array([-left, -forward]) / math.hypot(forward, left) * 90
        cv2.arrowedLine(img, centre.tolist(), tip.astype(int).tolist(), GREEN, 10, tipLength=0.35)
    if mission.altitude.covered() and mission.dry:
        write('HEIGHT UNKNOWN: the sensor below is covered', 115, 1.1, RED)
    else:
        write(words(order), 115, 1.1, YELLOW)
    write(mission.why, 365, 0.7, RED)
    write(f'speed: forward {cmd.linear.x:+.2f}  left {cmd.linear.y:+.2f}  up {cmd.linear.z:+.2f} '
          f'm/s  turn {math.degrees(cmd.angular.z):+.0f} deg/s', 410, 0.55)
    return img
