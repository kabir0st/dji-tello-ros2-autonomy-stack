"""Tests of the ROS-free modules: python3 -m pytest test/test_navigation.py."""
import math
from pathlib import Path

from navigation.altitude import Altitude
from navigation.camera import Camera
from navigation.localizer import Localizer
from navigation.occupancy import Occupancy
from navigation.site import Site
from navigation.utils import CAMERA_TILT, camera_to_body
import numpy as np
import pytest

CONFIG = Path(__file__).parents[1] / 'config'
TABLE = (0.8, -0.5, 0.4)        # where the tests put the table on the map


def look(place, true, rng=None):
    """Let a Localizer see every leg from the true pose."""
    from navigation.site import place as put
    for number, leg in enumerate(put(TABLE, place.site.legs)):
        away = leg - true[:2]
        noise = rng.normal(0, (0.02, 0.01)) if rng else (0, 0)
        place.see(number, np.hypot(*away) + noise[0],
                  math.atan2(away[1], away[0]) - true[2] + noise[1])


def test_table_is_placed_and_legs_pull_the_drone_back():
    place = Localizer(Site(CONFIG / 'site.yaml'))
    rng = np.random.default_rng(0)
    for _ in range(10):
        look(place, (0, 0, 0), rng)
    assert place.place_table() < 0.03
    assert np.allclose(place.table, TABLE, atol=0.05)

    for _ in range(50):                             # 1 m forward, but the Tello says 0.9 m
        place.move((0.18, 0), 0, 0.1)
    assert abs(place.x[0] - 0.9) < 0.01
    assert place.unsure() > 0.08                    # it knows that it does not know
    for _ in range(10):
        look(place, (1, 0, 0), rng)
    assert math.dist(place.x[:2], (1, 0)) < 0.05
    assert place.unsure() < 0.04


def test_altitude_is_above_the_floor_not_above_the_pot():
    altitude = Altitude()
    for down in (0.35, 0.36, 0.15, 0.16, 0.17):     # over a 20 cm pot
        altitude.see_down(down)
    assert altitude.height() == pytest.approx(0.36, abs=0.03)
    altitude.see_down(0.37)                         # and off it again
    assert altitude.height() == pytest.approx(0.37)
    altitude.see_down(0.67)                         # off the edge of a platform
    assert altitude.height() == pytest.approx(0.67)
    assert altitude.climb(0.35) < 0


@pytest.mark.parametrize('sign', [1, -1])
def test_altitude_sees_the_edge_of_a_pot_while_the_drone_drops(sign):
    altitude = Altitude()
    z = 0.90
    for climbed, pot in [(-0.03, 0)] * 18 + [(0, 0.15)] * 5 + [(-0.05, 0)] + [(0, 0)] * 5:
        z += climbed
        altitude.see_down(z - pot, sign * climbed)      # which sign the Tello gives is not known
        assert altitude.height() == pytest.approx(z, abs=0.02)


def test_altitude_believes_a_close_tabletop():
    altitude = Altitude()
    altitude.see_down(0.35)
    assert altitude.climb(0.35) == 0
    altitude.see_top(0.55)
    assert altitude.climb(0.35) < 0


def see_box(grid, pose, box, times=3):
    """Show the grid a round thing (x, y, radius) as the depth camera would."""
    bearings = np.radians(np.arange(-26, 27, 2))
    away = np.subtract(box[:2], pose[:2])
    d = np.hypot(*away)
    off = np.abs(bearings - (math.atan2(away[1], away[0]) - pose[2]))
    ranges = np.where((off < math.atan2(box[2], d)) & (d < 1.5), d - box[2], np.inf)
    for _ in range(times):
        grid.see(pose, bearings, ranges, 1.5)


def test_grid_goes_around_and_remembers():
    grid = Occupancy()
    assert np.allclose(grid.next_step((0, 0), (2, 0)), (2, 0))
    see_box(grid, (0, 0, 0), (1.0, 0, 0.06))
    at, way = np.zeros(2), []
    for _ in range(200):
        step = np.subtract(grid.next_step(at, (2.0, 0.0)), at)
        at = at + step * min(1, 0.05 / max(np.linalg.norm(step), 1e-9))
        way.append(at)
    assert math.dist(at, (2, 0)) < 0.05
    assert min(math.dist(p, (1, 0)) for p in way) > 0.2
    see_box(grid, (2, 0, 0), (9, 9, 0.1), times=20)     # looking the other way: still there
    assert len(grid.occupied()) > 0
    see_box(grid, (0, 0, 0), (9, 9, 0.1), times=10)     # looking through it: gone
    assert len(grid.occupied()) == 0


def test_a_thin_pole_that_is_often_missed_stays_on_the_map():
    grid = Occupancy()
    for _ in range(10):
        see_box(grid, (0, 0, 0), (1.0, 0.05, 0.04), times=1)
        see_box(grid, (0, 0, 0), (9, 9, 0.1), times=1)      # the pole was not seen in this one
    assert grid.clearance([(1.0, 0.05)])[0] < 0.1


def test_grid_knows_what_it_has_looked_at():
    grid = Occupancy()
    assert not grid.looked_at(np.zeros(2), (2, 0))
    see_box(grid, (0, 0, 0), (9, 9, 0.1), times=1)
    assert not grid.looked_at(np.zeros(2), (2, 0))      # once is not enough to trust it
    see_box(grid, (0, 0, 0), (9, 9, 0.1), times=2)
    assert grid.looked_at(np.zeros(2), (2, 0))          # only the next metre counts
    assert not grid.looked_at(np.zeros(2), (0, 2))
    assert not grid.looked_at(np.array([1.0, 0]), (2, 0))


def test_grid_says_when_there_is_no_way():
    grid = Occupancy()
    grid.seen[60, :] = 5                            # a wall across the whole map
    grid.update()
    assert grid.next_step((0, 0), (3, 0)) is None
    assert grid.free_spot(np.array([1.05, 0.0])) is not None      # a spot next to the wall
    assert math.dist(grid.free_spot(np.array([1.05, 0.0])), (1.05, 0)) > 0.2


@pytest.mark.parametrize('gap, free', [(0.35, False), (0.57, True)])
def test_the_drone_keeps_10_cm_free_on_each_side(gap, free):
    posts = np.array([(1.0, y) for y in np.arange(-5, 5.1, 0.1) if abs(y) > gap / 2 + 0.05])
    grid = Occupancy(np.concatenate([posts, [(1.0, -gap / 2), (1.0, gap / 2)]]))
    path = grid.path(tuple(grid.cells((0, 0))), tuple(grid.cells((2, 0))))
    assert (path is not None) == free
    if free:
        assert grid.clearance([grid.centres[cell] for cell in path]).min() >= 0.2


@pytest.mark.parametrize('turn', [0.0, 0.3, 0.8])
def test_every_lane_end_can_be_reached_on_the_desk(turn):
    site = Site(CONFIG / 'site.yaml')
    place = Localizer(site)
    place.table = (0.8, -0.5, turn)
    grid = Occupancy(place.on_map(site.legs))
    for home in ((0.6, -1.5), (-1.5, 0.3), (2.6, 0.3), (0.6, 2.0)):
        gate = site.gate(home)
        stops = [gate, *(end for lane in site.lanes(gate) for end in lane), gate]
        stops = [place.on_map(stop) for stop in stops]
        for a, b in zip(stops, stops[1:]):
            assert grid.next_step(a, b) is not None
            assert np.allclose(grid.free_spot(b), b)


@pytest.fixture
def depth(monkeypatch):
    pytest.importorskip('onnxruntime')
    from navigation import depth
    monkeypatch.setattr(depth, 'load', lambda path: None)
    return depth


@pytest.mark.parametrize('scale', [0.4, 1.0, 4.0])
@pytest.mark.parametrize('pitch', [-4, 0, 4])
def test_depth_finds_things_and_the_tabletop(depth, scale, pitch):
    camera = Camera(CONFIG / 'tello_front_960x720.yaml', CAMERA_TILT)
    eye = depth.Depth(None, camera)
    height, tabletop, pitch = 0.50, 0.70, math.radians(pitch)
    rays = camera_to_body(eye.rays, camera.tilt + pitch)
    with np.errstate(divide='ignore'):
        picture = np.where(rays[2] < 0, height / -rays[2], (tabletop - height) / rays[2])
    picture = np.minimum(picture, 6 / rays[0])                       # a wall 6 m away
    pole = 1.0 / rays[0]                                             # a pole 1 m ahead
    picture = np.where(np.abs(rays[1] * pole) < 0.04, np.minimum(picture, pole), picture)

    points = eye.points(picture * scale, pitch, height)
    ranges = depth.things(points)
    assert ranges[13] == pytest.approx(1.0, abs=0.05)                # straight ahead
    assert np.isinf(ranges[[2, 6, 20, 24]]).all()                    # nothing to the sides
    assert depth.height_from_top(points, height, tabletop) == pytest.approx(height, abs=0.05)


def test_pot_distance_from_its_foot(depth):
    from navigation.pots import PotDetector
    camera = Camera(CONFIG / 'tello_front_960x720.yaml', CAMERA_TILT)
    camera.dist = np.zeros(5)
    finder = PotDetector(None, camera)
    height, foot = 0.35, np.array([1.2, 0.2])
    # the way from the camera to the foot of the pot, in the camera's axes
    c, s = math.cos(CAMERA_TILT), math.sin(CAMERA_TILT)
    z, y = c * foot[0] + s * height, -s * foot[0] + c * height
    u, v = (camera.K @ np.array([-foot[1] / z, y / z, 1]))[:2]
    finder.boxes = lambda bgr: [np.array([u - 40, v - 150, u + 40, v])]
    (bearing, distance, top, _), = finder.find(None, 0.0, height)
    assert bearing == pytest.approx(math.atan2(foot[1], foot[0]), abs=0.01)
    assert distance == pytest.approx(np.hypot(*foot) + 0.05, abs=0.03)
    assert 0.15 < top < 0.25                         # 150 px tall at 1.2 m
