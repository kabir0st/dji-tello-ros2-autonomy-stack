"""Search Mode (/mission/search): find a plant pot, hover over it and come home."""
import math
import time

from navigation.mission.steps import (face_point, find_leg, find_table, go_home, go_to, hold,
                                      look_around, takeoff)
from navigation.utils import HOVER_S, MARGIN, NoTable, SLOW_LOOK_S, UNSURE
import numpy as np


def in_front(altitude):
    """Return how many m from the middle of a pot its foot is still in the picture, just."""
    return 1.9 * altitude + 0.15        # the camera sees 31 deg down at most, and this is 28


def search_mode(mission):
    """
    Hover over one pot and come home. The table only shows where the drone is.

    It looks ahead first, then turns, and takes the closest pot of the first look that shows one.
    """
    if mission.count_publishers('/perception/pots') == 0:
        raise RuntimeError('the objects node is not running, so no pot can be found')
    takeoff(mission)
    mission.needs_table = False
    try:
        find_table(mission)
    except NoTable as error:
        mission.say(f'{error}: going on without it')

    mission.say('looking for pots')
    look_for_pot(mission, lambda: any(pot.sure() for pot in mission.pots))
    here = mission.localizer.x[:2].copy()
    pots = sorted((pot for pot in mission.pots if pot.sure()),
                  key=lambda pot: math.dist(pot.point, here))
    result = 'no pot found'
    for pot in pots:
        if visit(mission, pot):
            result = 'one pot visited'
            break       # only one
    go_home(mission)
    mission.say(f'search mode done: {result}')


def look_for_pot(mission, done):
    """Look around until done(). Two pictures each way are enough if they leave no pot in doubt."""
    def ready():
        sure = all(pot.sure() for pot in mission.pots)
        return done() or mission.pictures >= (2 if sure else 3)

    look_around(mission, done, SLOW_LOOK_S, ready)


def visit(mission, pot):
    """
    Fly over a pot and hover there, or next to it if it is too tall to fly over.

    Return False if it is not there or there is no way to it.
    """
    way = mission.localizer.x[:2] - pot.point
    # it may get closer than it thinks
    away = in_front(mission.site.altitude) + mission.localizer.unsure()
    go_to(mission, pot.point + way * away / max(0.01, np.linalg.norm(way)))

    # the drone may have drifted since it saw the pot: forget where it was and look again. First
    # at a leg, as the pot is put on the map from where the drone thinks it is
    if mission.localizer.unsure() > UNSURE and mission.leg_in_reach() is not None:
        find_leg(mission)
    mission.pots = [other for other in mission.pots
                    if not mission.same_place(other.point, pot.point)]
    came = time.time()

    def there():
        return [seen for seen in mission.pots if seen.last > came]

    face_point(mission, pot.point)
    look_for_pot(mission, lambda: any(mission.same_place(seen.point, pot.point)
                                      for seen in there()))
    if not there():
        mission.say('the pot is not there')
        return False
    pot = min(there(), key=lambda seen: math.dist(seen.point, pot.point))

    spot = go_to(mission, pot.point)
    if spot is None:
        return False
    pot.visited = True
    over = math.dist(spot, pot.point) < MARGIN
    mission.say(f'{"over" if over else "next to"} pot {mission.pots.index(pot) + 1}')
    hold(mission, HOVER_S, spot)
    return True
