from navigation.mission.steps import find_table, go_to, takeoff


def grid_mode(mission):
    """Fly the grid under the table, leave the way the drone came in, land at home."""
    takeoff(mission)
    find_table(mission)
    gate = entry_gate(mission)
    go_to(mission, gate)
    grid_scan(mission)
    go_to(mission, gate)             # the way in is the way out
    go_to(mission, mission.home)
    check_table(mission)
    mission.call('land')
    mission.say('grid mode done')


# ---- the steps only Grid Mode has


def entry_gate(mission):
    """
    Return the gate, in table coordinates.

    It is the point just outside the middle of the table side closest to the drone. The
    drone goes in and comes out through it.
    """
    mission.say('entry gate: TODO')
    return None


def grid_scan(mission):
    """Fly through every grid square of the table, in lawnmower order."""
    for point in mission.site.waypoints():
        go_to(mission, point)


def check_table(mission):
    """
    Before landing: make sure the table is where it was at take-off.

    Turn to the table and read it again. The drone should be within MARGIN of mission.home;
    if it is not, fly the difference and check again.
    """
    mission.say('check table: TODO')
