"""
Steps both modes use.

Each step is a function that gets the Mission node (navigation/node.py). Points and headings are
on the map: origin = the take-off spot, x = the way the nose pointed there. Everything that moves
the drone goes through fly(), so the height is held all the time.
"""
import math
import time

from navigation.occupancy import Occupancy, SAFE
from navigation.utils import (DT, GO_TO_S, LOOK_S, LOST, MARGIN, MIN_LEGS, rotate,
                              SEARCH_STEP_DEG, TAG_RANGE, UNSURE, wrap)
import numpy as np


def fly(mission, point, heading):
    """Fly for DT towards a point with the nose to a heading. At the point: hover there."""
    x, y, now = mission.localizer.x
    forward, left = rotate(np.subtract(point, (x, y)), -now)
    if math.hypot(forward, left) < MARGIN / 2:
        forward, left = 0.0, 0.0
    mission.steer(forward, left, wrap(heading - now))
    mission.sleep(DT)


def clear_spot(mission):
    """Return where to hover: here, or close by with more room, the more the less sure it is."""
    here = mission.localizer.x[:2].copy()
    spot = mission.grid.free_spot(here, SAFE + mission.localizer.unsure())
    return here if spot is None else spot


def hold(mission, seconds, point=None):
    """Hover over a point, or where the drone is."""
    point = clear_spot(mission) if point is None else point
    end = time.time() + seconds
    while time.time() < end:
        fly(mission, point, mission.look)


def takeoff(mission):
    """Take off, start the map here and go to flight height."""
    mission.call('takeoff')
    mission.restart()
    change_height(mission, mission.site.altitude)


def change_height(mission, height):
    """Go up or down on the spot, and stay at that height from here on."""
    mission.say(f'{"by hand: " if mission.dry else ""}going to {height:.2f} m above the floor')
    mission.height = height
    spot = mission.localizer.x[:2].copy()
    end = time.time() + GO_TO_S
    while not mission.dry:
        now = mission.altitude.height()
        if now is not None and abs(now - height) < MARGIN:
            break
        if time.time() > end:
            raise RuntimeError(f'cannot get to {height:.2f} m')
        fly(mission, spot, mission.look)


def face(mission, heading):
    """Turn on the spot to a heading, and keep the nose there from here on."""
    mission.look = wrap(heading)
    spot = clear_spot(mission)
    deg = math.degrees(wrap(heading - mission.localizer.x[2]))
    close = 15 if mission.dry else 5
    if mission.dry and abs(deg) > close:
        mission.say(f'by hand: turn {abs(deg):.0f} deg {"left" if deg > 0 else "right"}')
    end = time.time() + GO_TO_S
    while abs(wrap(heading - mission.localizer.x[2])) > math.radians(close):
        if time.time() > end and not mission.dry:
            raise RuntimeError('cannot turn')
        fly(mission, spot, heading)


def face_point(mission, point):
    """Turn to a point on the map."""
    x, y = np.subtract(point, mission.localizer.x[:2])
    face(mission, math.atan2(y, x))


def look_around(mission, done):
    """Turn in steps, looking each way, until done() says so. False if a full turn did not do."""
    start = mission.localizer.x[2]
    for step in range(1, 360 // SEARCH_STEP_DEG + 1):
        hold(mission, LOOK_S)
        if done():
            return True
        face(mission, start + math.radians(step * SEARCH_STEP_DEG))
    return done()


def find_table(mission):
    """Look around for the legs, put the table on the map, and set the gate and the lanes."""
    mission.say('looking for the table')
    place, site = mission.localizer, mission.site
    found = []

    def enough():
        """Three legs, or two and the last look showed no other: the drone drifts as it turns."""
        found.append(len(place.sightings))
        return found[-1] >= MIN_LEGS or found[-2:] == [2, 2]

    for _ in range(2):
        look_around(mission, enough)
        # the drone drifted while it turned: fly closer and look at each leg seen again
        seen, place.sightings = place.sightings, {}
        if not seen:
            break
        middle = np.mean([points[-1] for points in seen.values()], axis=0)
        way = place.x[:2] - middle
        if not mission.dry:      # by hand it cannot tell that it moves before it has the table
            go_to(mission, middle + way * min(1, 0.9 / np.linalg.norm(way)))
        for number, points in reversed(seen.items()):
            if number not in place.sightings:
                face_point(mission, points[-1])
                hold(mission, LOOK_S)
        if len(place.sightings) >= 2:
            break
    if len(place.sightings) < 2:
        mission.say('no table found')
        return False
    wrong = place.place_table()
    if wrong > 2 * MARGIN:
        raise RuntimeError(f'the legs seen are {wrong:.2f} m off those in site.yaml')
    # what was seen until now is off by the drift: start again, it will be seen again
    mission.grid, mission.pots = Occupancy(place.legs), []
    gate = site.gate(rotate(np.negative(place.table[:2]), -place.table[2]))     # closest to home
    mission.gate = place.on_map(gate)
    mission.lanes = [place.on_map(lane) for lane in site.lanes(gate)]
    mission.say(f'table found from {len(place.sightings)} legs, {wrong * 100:.0f} cm off')
    return True


def find_leg(mission):
    """Too unsure of the place: stop and look at a leg, or around if it is not seen."""
    mission.say('unsure of the place: looking for a leg')
    face_point(mission, mission.leg_in_reach())
    used = mission.localizer.used
    look_around(mission, lambda: mission.localizer.used > used)
    if mission.localizer.unsure() > LOST and not mission.dry:
        raise RuntimeError('lost: no leg seen')


def go_to(mission, point):
    """
    Fly to a point, around the things on the map.

    The drone turns to the way only if that was never in a picture. Once it knows the way is
    free it can fly with the nose to a leg, so it always knows where it is.
    Return where the drone got to: the point, or the closest free spot if something is on it.
    None if there is no way, or not in GO_TO_S. The point may move while the drone flies to it.
    """
    text = f'going to {point[0]:.2f} {point[1]:.2f}'
    mission.say(text)
    end = time.time() + GO_TO_S
    # in the hand the Tello reports no speed: after 3 s without a leg it does not know its place
    most = enough = 0.5 if mission.dry else UNSURE
    while True:
        at = mission.localizer.x[:2]
        goal = mission.grid.free_spot(point)
        step = None if goal is None else mission.grid.next_step(at, goal)
        mission.target = goal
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
            face_point(mission, step)
            hold(mission, 2 * LOOK_S)
            mission.grid.trust(at, step)
        elif time.time() > end and not mission.dry:      # by hand takes as long as it takes
            mission.say(f'not there after {GO_TO_S:.0f} s')
            return None
        else:
            fly(mission, step, mission.look)


def go_home(mission):
    """Leave by the gate, fly to the take-off spot, check the place with the table and land."""
    if mission.gate is not None:
        go_to(mission, mission.gate)
    if go_to(mission, (0.0, 0.0)) is None:
        raise RuntimeError('no way home')
    if mission.leg_in_reach(2 * TAG_RANGE) is not None:
        face_point(mission, np.mean(mission.localizer.legs, axis=0))
        hold(mission, LOOK_S)
        go_to(mission, (0.0, 0.0))
    mission.call('land')
