"""
Steps both modes use. A dummy only says its name; fill them in one at a time.

Each step is a function that gets the Mission node (navigation/node.py): its position, its
localizer, and call(), turn(), sleep() and say().
"""
from navigation.localizer import Localizer


def takeoff(mission):
    mission.call('takeoff')
    mission.pos[:] = 0                 # the take-off frame starts here; [:] keeps the array
    mission.yaw0 = mission.yaw         # and its x axis is the way the drone faces now
    mission.localizer = Localizer(mission.site)    # legs seen before were in the old frame
    mission.home = None


def find_table(mission):
    """
    Turn in SEARCH_STEP_DEG steps until the table is placed (two legs in one picture).

    Then save mission.home: the take-off spot in table coordinates. A full turn without the
    table raises RuntimeError, and the drone lands.
    """
    mission.say('find table: TODO')


def go_to(mission, point):
    """
    Fly to a point in table coordinates; done when the drone is within MARGIN of it.

    The drone's place comes from mission.localizer.pose(), not from mission.pos alone, and it
    flies through /tello/cmd_vel. The one movement for the gate, the grid and home.
    """
    mission.say(f'go to {point}: TODO')
