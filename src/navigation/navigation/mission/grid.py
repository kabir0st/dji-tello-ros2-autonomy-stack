"""Grid Mode (/mission/grid): fly every lane under the table and come home."""
from navigation.mission.steps import find_table, go_home, go_to, takeoff
from navigation.utils import rotate
import numpy as np


def grid_mode(mission):
    takeoff(mission)
    find_table(mission)
    set_lanes(mission)
    go_to(mission, mission.gate)         # in through the side closest to home
    for start, end in mission.lanes:
        go_to(mission, start)            # a lane end with no way to it is left out
        go_to(mission, end)
    go_to(mission, mission.gate)
    go_home(mission)
    mission.say('grid mode done')


def set_lanes(mission):
    """Put the gate, on the table side closest to home, and the lanes on the map."""
    place, site = mission.localizer, mission.site
    gate = site.gate(rotate(np.negative(place.table[:2]), -place.table[2]))
    mission.gate = place.on_map(gate)
    mission.lanes = [place.on_map(lane) for lane in site.lanes(gate)]
