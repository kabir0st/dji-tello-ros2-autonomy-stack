"""Grid Mode (/mission/grid): fly every lane under the table and come home."""
from navigation.mission.steps import find_table, go_home, go_to, takeoff


def grid_mode(mission):
    takeoff(mission)
    find_table(mission)
    go_to(mission, mission.gate)         # in through the side closest to home
    for start, end in mission.lanes:
        go_to(mission, start)            # a lane end with no way to it is left out
        go_to(mission, end)
    go_home(mission)
    mission.say('grid mode done')
