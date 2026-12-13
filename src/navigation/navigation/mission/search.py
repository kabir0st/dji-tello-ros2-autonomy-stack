"""Search Mode (/mission/search): find the plant pots and hover over each one."""
import math
import time

from navigation.mission.steps import (face_point, find_table, go_home, go_to, hold, look_around,
                                      takeoff)
from navigation.utils import HOVER_S, LOOK_S, MARGIN
import numpy as np

IN_FRONT = 1.1      # m from the middle of a pot: close, and its foot is still in the picture


def search_mode(mission):
    """Go over every pot: those seen from the gate, then those along the lanes."""
    if mission.count_publishers('/perception/pots') == 0:
        raise RuntimeError('the objects node is not running, so no pot can be found')
    takeoff(mission)
    find_table(mission)
    go_to(mission, mission.gate)
    # look in under the table: from a lane a pot can be too close to be in the picture
    face_point(mission, np.mean(mission.localizer.legs, axis=0))
    hold(mission, 2 * LOOK_S)
    visit_pots(mission)
    for start, end in mission.lanes:
        go_to(mission, start)
        face_point(mission, end)         # look along the lane for pots
        hold(mission, 2 * LOOK_S)
        visit_pots(mission)
        go_to(mission, end)
    visit_pots(mission)
    go_home(mission)
    mission.say(f'search mode done: {sum(pot.visited for pot in mission.pots)} pots')


def visit_pots(mission):
    """Hover over each pot not visited yet, the closest first."""
    while True:
        done = [pot.point for pot in mission.pots if pot.visited]
        waiting = [pot for pot in mission.pots
                   if pot.sure() and not pot.visited and not pot.gone
                   and not any(mission.same_place(pot.point, point) for point in done)]
        if not waiting:
            return
        visit(mission, min(waiting, key=lambda pot: math.dist(pot.point, mission.localizer.x[:2])))


def visit(mission, pot):
    """Fly over a pot and hover there, or next to it if it is too tall to fly over."""
    way = mission.localizer.x[:2] - pot.point
    go_to(mission, pot.point + way * IN_FRONT / max(0.01, np.linalg.norm(way)))

    # the drone may have drifted since it saw the pot: look again, and take the one that is there
    came = time.time()
    face_point(mission, pot.point)
    look_around(mission, lambda: any(seen.last > came for seen in mission.pots))
    there = [seen for seen in mission.pots if seen.last > came and not seen.visited]
    if pot not in there:
        pot.gone = True
        if not there:
            mission.say('the pot is not there')
            return
        pot = min(there, key=lambda seen: math.dist(seen.point, pot.point))

    spot = go_to(mission, pot.point)
    pot.visited = True
    if spot is not None:
        over = math.dist(spot, pot.point) < MARGIN
        mission.say(f'{"over" if over else "next to"} pot {mission.pots.index(pot) + 1}')
        hold(mission, HOVER_S, spot)
