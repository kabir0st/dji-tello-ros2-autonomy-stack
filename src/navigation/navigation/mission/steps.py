"""
Steps both modes use.

Each step is a function that gets the Mission node (navigation/node.py). Points and headings are
on the map: origin = the take-off spot, x = the way the nose pointed there. Everything that moves
the drone goes through fly(), so the height is held all the time.
"""
import math
import time

from navigation import orders
from navigation.occupancy import Occupancy, SAFE, WIDE
from navigation.utils import (DT, GO_TO_S, LOOK_S, LOST, MARGIN, MIN_LEGS, NoTable, rotate,
                              SEARCH_STEP_DEG, SLOW_LOOK_S, UNSURE, WATCH_DEG, wrap)
import numpy as np


def fly(mission, point, heading):
    """Fly for DT towards a point with the nose to a heading. At the point: hover there."""
    x, y, now = mission.localizer.x
    forward, left = rotate(np.subtract(point, (x, y)), -now)
    mission.steer(forward, left, wrap(heading - now))
    mission.sleep(DT)


def clear_spot(mission):
    """Return where to hover: here, or close by with more room, the more the less sure it is."""
    here = mission.localizer.x[:2].copy()
    spot = mission.grid.free_spot(here, SAFE + mission.localizer.unsure())
    # never back off into a place that was not in a picture: something can be there
    return here if spot is None or not mission.grid.looked_at(here, spot) else spot


def hold(mission, seconds, point=None, ready=lambda: False):
    """Hover over a point, or where the drone is, for so many seconds or until ready()."""
    point = clear_spot(mission) if point is None else point
    end = time.time() + seconds
    while time.time() < end and not ready():
        fly(mission, point, mission.look)


def takeoff(mission):
    """Take off, start the map here and go to the flight height: the same for the whole flight."""
    mission.call('takeoff')
    mission.restart()
    height = mission.site.altitude
    mission.say(f'going to {height:.2f} m above the floor')
    spot = mission.localizer.x[:2].copy()
    end = time.time() + GO_TO_S
    while abs((mission.altitude.height() or 0) - height) > MARGIN / 2:
        if time.time() > end and not mission.dry:
            raise RuntimeError(f'cannot get to {height:.2f} m')
        fly(mission, spot, mission.look)
    mission.grid = Occupancy()      # from higher up the tabletop looked like a wall


def face(mission, heading):
    """Turn on the spot to a heading, and keep the nose there from here on."""
    mission.look = wrap(heading)
    spot = clear_spot(mission)
    close = 15 if mission.dry else 5
    end = time.time() + GO_TO_S
    while abs(wrap(heading - mission.localizer.x[2])) > math.radians(close):
        if time.time() > end and not mission.dry:
            raise RuntimeError('cannot turn')
        fly(mission, spot, heading)
    mission.pictures = 0


def face_point(mission, point):
    """Turn to a point on the map."""
    x, y = np.subtract(point, mission.localizer.x[:2])
    face(mission, math.atan2(y, x))


def look_around(mission, done, seconds=LOOK_S, ready=lambda: False):
    """
    Turn in steps, looking each way, until done() says so. False if a full turn did not do.

    A look takes so many seconds, or less when ready() says it has seen enough that way.
    """
    start = mission.localizer.x[2]
    for step in range(1, 360 // SEARCH_STEP_DEG + 1):
        hold(mission, seconds, ready=ready)
        if done():
            return True
        face(mission, start + math.radians(step * SEARCH_STEP_DEG))
    return done()


def find_table(mission):
    """Look around for the legs and put the table on the map: they show where the drone is."""
    mission.say('looking for the table')
    place = mission.localizer
    looks = []

    def enough():
        looks.append(place.sightings)
        place.sightings = {}
        return len({number for look in looks for number in look}) >= MIN_LEGS

    # the table is placed from one look: the drone hovered, so what it saw fits together
    if look_around(mission, enough) and len(looks[-1]) < MIN_LEGS:
        # not in the same look: turn to the middle between them
        seen = [points[-1] for look in looks for points in look.values()]
        face_point(mission, np.mean(seen, axis=0))
        hold(mission, LOOK_S)
        enough()
    place.sightings = looks[-1]
    if len(place.sightings) < MIN_LEGS:
        raise NoTable('no table found')
    legs = len(place.sightings)
    wrong = place.place_table()
    if wrong > MARGIN:
        raise NoTable(f'the legs seen are {wrong:.2f} m off those in site.yaml')
    mission.grid = Occupancy(place.legs)
    mission.say(f'table found from {legs} legs, {wrong * 100:.0f} cm off')


def find_leg(mission):
    """Too unsure of the place: stop and look at a leg, or around if it is not seen."""
    mission.say('unsure of the place: looking for a leg')
    face_point(mission, mission.leg_in_reach())
    enough = mission.localizer.used + 5

    def seen():
        return mission.localizer.used >= enough

    look_around(mission, seen, ready=seen)
    if mission.needs_table and mission.localizer.unsure() > LOST and not mission.dry:
        raise RuntimeError('lost: no leg seen')


def off_the_nose(mission, point):
    """Return how many degrees a point on the map is to the side of the nose."""
    x, y = np.subtract(point, mission.localizer.x[:2])
    return math.degrees(abs(wrap(math.atan2(y, x) - mission.look)))


def why(mission, at, goal, step):
    """Say why the drone goes to step and not straight to goal."""
    way = mission.grid.blocked(at, goal)
    if way is None or step is goal:
        return ''
    ahead, to_step = np.subtract(goal, at), np.subtract(step, at)
    point = at + ahead * way / max(0.01, np.linalg.norm(ahead))
    what = 'leg' if mission.grid.to_legs(point) < WIDE else 'obstacle'
    return orders.around(what, way + WIDE, wrap(math.atan2(*ahead[::-1]) - mission.localizer.x[2]),
                         ahead[0] * to_step[1] - ahead[1] * to_step[0])


def go_to(mission, point, leg=None):
    """
    Fly to a point, around the things on the map.

    The drone turns to the way only if that was never in a picture. Once it knows the way is
    free it can fly with the nose to a leg, so it always knows where it is: give one to keep the
    nose on it.
    Return where the drone got to: the point, or the closest free spot if something is on it.
    None if there is no way, or not in GO_TO_S. The point may move while the drone flies to it.
    """
    text = f'going to {point[0]:.2f} {point[1]:.2f}'
    mission.say(text)
    end = time.time() + GO_TO_S
    # in the hand only the legs show that it moves: after 3 s without one its place is not known
    most = enough = 0.5 if mission.dry else UNSURE
    while True:
        at = mission.localizer.x[:2]
        goal = mission.grid.free_spot(point)
        step = None if goal is None else mission.grid.next_step(at, goal)
        mission.target, mission.why = goal, ''
        if step is None:
            mission.say(f'no way to {point[0]:.2f} {point[1]:.2f}')
            return None
        if math.dist(at, goal) < MARGIN:
            mission.reached.append(tuple(goal))
            return goal
        if mission.localizer.unsure() > enough and mission.leg_in_reach() is not None:
            find_leg(mission)
            enough = max(most, 1.5 * mission.localizer.unsure())        # it got no better: go on
            mission.say(text)
        elif mission.sees_things() and not mission.grid.looked_at(at, step):
            mission.why = 'this way was not looked at yet: looking'
            face_point(mission, step)
            here, stop = mission.localizer.x[:2].copy(), time.time() + SLOW_LOOK_S
            while time.time() < stop and not mission.grid.looked_at(at, step):
                fly(mission, here, mission.look)
            mission.grid.trust(at, step)
        elif leg is not None and off_the_nose(mission, leg) > WATCH_DEG:
            face_point(mission, leg)
        elif time.time() > end and not mission.dry:      # by hand takes as long as it takes
            mission.say(f'not there after {GO_TO_S:.0f} s')
            return None
        else:
            mission.why = why(mission, at, goal, step)
            fly(mission, step, mission.look)


def go_home(mission):
    """Fly to the take-off spot, check the place with the table if there is one, and land."""
    if go_to(mission, (0.0, 0.0)) is None:
        raise RuntimeError('no way home')
    if mission.leg_in_reach() is not None:
        face_point(mission, np.mean(mission.localizer.legs, axis=0))
        hold(mission, LOOK_S)
        go_to(mission, (0.0, 0.0))
    mission.call('land')
