"""Grid Mode (/mission/grid): fly under the table, over one lane or two, and come home."""
import math

from navigation.mission.steps import find_table, go_home, go_to, takeoff
from navigation.utils import rotate
import numpy as np


HOP = 0.5       # m: the drone aims this far along a lane, so it cannot drift far off the line


def grid_mode(mission):
    takeoff(mission)
    find_table(mission)
    set_path(mission)
    start, far_end, last_end, out = mission.path
    # the nose stays on a far leg all the way, also flying back: the tags are on the side facing
    # home, and without a tag the drone slides away without knowing it
    leg = far_leg(mission, far_end)
    go_to(mission, start, leg)
    fly_line(mission, start, far_end, leg)
    leg = far_leg(mission, last_end)
    fly_line(mission, far_end, last_end, leg)       # with one lane this is the same point
    fly_line(mission, last_end, out, leg)
    go_home(mission)
    mission.say('grid mode done')


def fly_line(mission, start, end, leg):
    """Fly the straight line from start to end with the nose on a leg."""
    hops = math.ceil(math.dist(start, end) / HOP)
    for n in range(1, hops + 1):
        go_to(mission, start + (end - start) * n / hops, leg)


def set_path(mission):
    """Put the path on the map, in and out through the table side closest to home."""
    place = mission.localizer
    home = rotate(np.negative(place.table[:2]), -place.table[2])
    mission.path = place.on_map(mission.site.path(home))


def far_leg(mission, end):
    """Return the leg closest to the far end of a lane."""
    return min(mission.localizer.legs, key=lambda leg: math.dist(leg, end))
