"""Tests of the ROS-free modules: python3 -m pytest test/test_navigation.py."""
import math
from pathlib import Path
from types import SimpleNamespace

from navigation.altitude import Altitude
from navigation.camera import Camera
from navigation.localizer import Localizer
from navigation.occupancy import Occupancy
from navigation.orders import around, words
from navigation.site import Site
from navigation.slide import FASTEST, Slide
from navigation.utils import CAMERA_TILT, camera_to_body, MARGIN, MIN_SPEED, NoTable
import cv2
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

    for _ in range(50):                             # 1 m forward, but it thinks 0.9 m
        place.move((0.18, 0), 0, 0.1)
    assert abs(place.x[0] - 0.9) < 0.01
    assert place.unsure() > 0.08                    # it knows that it does not know
    for _ in range(10):
        look(place, (1, 0, 0), rng)
    assert math.dist(place.x[:2], (1, 0)) < 0.05
    assert place.unsure() < 0.04


def test_a_table_that_is_not_the_one_in_site_yaml_is_not_placed():
    place = Localizer(Site(CONFIG / 'site.yaml'))
    place.sightings = {number: [1.5 * leg] for number, leg in enumerate(place.site.legs)}
    assert place.place_table() > MARGIN
    assert place.table is None and len(place.legs) == 0


def test_a_panel_that_does_not_fit_the_legs_is_refused(tmp_path):
    text = (CONFIG / 'site.yaml').read_text()
    site = Site(CONFIG / 'site.yaml')
    wrong = text.replace(f'width: {site.width:.2f}', 'width: 1.45')      # flown on 2026-12-14
    assert wrong != text
    (tmp_path / 'site.yaml').write_text(wrong)
    with pytest.raises(ValueError, match='outside the panel'):
        Site(tmp_path / 'site.yaml')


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


def test_altitude_sees_the_edge_of_a_pot_while_the_drone_drops():
    altitude = Altitude()
    z = 0.90
    for climbed, pot in [(-0.03, 0)] * 18 + [(0, 0.15)] * 5 + [(-0.05, 0)] + [(0, 0)] * 5:
        z += climbed
        altitude.see_down(z - pot, climbed)
        assert altitude.height() == pytest.approx(z, abs=0.02)


def test_altitude_knows_when_the_sensor_is_covered():
    altitude = Altitude()
    for down in [0.10] * 20:                        # on the floor
        altitude.see_down(down)
    assert not altitude.covered()
    for down in [0.49] * 5 + [0.10] * 8:
        altitude.see_down(down)
    assert not altitude.covered()                   # it can be a short look at a pot
    for down in [0.10] * 5:
        altitude.see_down(down)
    assert altitude.covered()
    altitude.see_down(0.60)
    assert not altitude.covered()
    assert altitude.height() == pytest.approx(0.60)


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
    assert min(math.dist(p, (1, 0)) for p in way) > 0.3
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


HOMES = [(0.6, -1.9), (-1.9, 0.8), (3.2, 0.8), (0.6, 3.6)]      # outside each side of the table


@pytest.mark.parametrize('home', HOMES)
@pytest.mark.parametrize('lanes', [1, 2])
def test_the_path_goes_straight_in_and_out_far_from_the_legs(lanes, home):
    site = Site(CONFIG / 'site.yaml')
    site.lanes = lanes
    start, far_end, last_end, out = site.path(home)
    assert math.dist(home, start) < math.dist(home, far_end)
    assert math.dist(home, start) <= math.dist(home, out)        # first the lane closest to home
    assert np.allclose(far_end - start, last_end - out)          # both lanes go the same way
    assert np.allclose(start, out) == (lanes == 1)
    grid = Occupancy(site.legs)
    for a, b in ((start, far_end), (far_end, last_end), (last_end, out)):
        assert grid.clearance(np.linspace(a, b, 50)).min() > 0.44
        assert grid.blocked(a, b) is None                        # straight, not around a leg


def floor_picture(camera, pose, height=0.85):
    """Return the front picture over a speckled floor, from (x, y, heading)."""
    from navigation.site import place as put
    rng = np.random.default_rng(0)
    floor = cv2.GaussianBlur(rng.integers(0, 255, (800, 800), np.uint8), (0, 0), 2)     # 2 cm
    floor = cv2.normalize(floor, None, 0, 255, cv2.NORM_MINMAX)
    v, u = np.mgrid[:camera.height, :camera.width].astype(float)
    K = camera.K
    ray = camera_to_body(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)),
                         camera.tilt)
    on_floor = put(pose, (ray[:2] * height / np.maximum(-ray[2], 0.01)).reshape(2, -1).T)
    cells = (on_floor * 100 + 400).reshape(*u.shape, 2).astype(np.float32)
    return cv2.remap(floor, cells[..., 0], cells[..., 1], cv2.INTER_LINEAR)


def fly_over(poses, told, change=lambda n, img: img):
    """Return the slide found on a flight over these places, when the map has it at told."""
    slide = Slide(Camera(CONFIG / 'tello_front_960x720.yaml', CAMERA_TILT))
    for n, (pose, on_map) in enumerate(zip(poses, told)):
        slide.see(change(n, floor_picture(slide.camera, pose)), 0.2 * n, on_map, 0.85)
    return slide


def test_a_slide_to_the_side_is_seen_on_the_floor():
    told = [(0.03 * n, 0, 0) for n in range(8)]                     # 0.15 m/s forward
    assert abs(fly_over(told, told).speed) < 0.01
    slid = [(x, -0.014 * n, 0) for n, (x, *_) in enumerate(told)]   # and 0.07 m/s to the right
    # the map never hears of it here, so the speed found keeps growing up to the limit
    assert fly_over(slid[:2], told[:2]).speed == pytest.approx(-0.035, abs=0.01)
    assert fly_over(slid, told).speed == -FASTEST


def test_a_turn_is_not_a_slide():
    told = [(0, 0, math.radians(n)) for n in range(6)]
    assert abs(fly_over(told, told).speed) < 0.015


def test_the_slide_fades_when_the_floor_does_not_tell():
    def somebody_walks_by(n, img):
        img[:, 100 + 30 * n:580 + 30 * n] = np.roll(img, 30 * n, axis=1)[:, 100:580]
        return img

    still = [(0, 0, 0)] * 8
    assert abs(fly_over(still, still, somebody_walks_by).speed) < 0.02
    slide = fly_over([(0, 0, 0), (0, 0.014, 0)], still)
    assert slide.speed > 0.02
    for n in range(10):
        slide.see(np.zeros((720, 960), np.uint8), 1 + n, None, 0.85)      # turning
    assert slide.speed < 0.005


@pytest.fixture
def depth(monkeypatch):
    pytest.importorskip('onnxruntime')
    from navigation import depth
    monkeypatch.setattr(depth, 'load', lambda path: None)
    return depth


def picture(eye, things, height=0.50, tabletop=0.70):
    """Return the depths of a floor, a tabletop 1.1 m ahead and things (distance, left, top)."""
    rays = camera_to_body(eye.rays, eye.tilt)
    with np.errstate(divide='ignore'):
        far = np.where(rays[2] < 0, height / -rays[2], (tabletop - height) / rays[2])
    wall = 6 / rays[0]
    far = np.where((rays[2] > 0) & (far * rays[0] < 1.1), wall, np.minimum(far, wall))
    for distance, left, top in things:
        at = distance / rays[0]
        hit = (np.abs(rays[1] * at - left) < 0.06) & (height + rays[2] * at < top)
        far = np.where(hit, np.minimum(far, at), far)
    return far


@pytest.mark.parametrize('scale', [0.8, 1.0, 1.6])
def test_depth_sees_what_is_in_the_way_and_not_what_is_flown_over(depth, scale):
    eye = depth.Depth(None, Camera(CONFIG / 'tello_front_960x720.yaml', CAMERA_TILT))
    things = [(1.0, 0.0, 2.0), (1.0, 0.3, 0.30), (1.0, -0.3, 0.45)]     # a pole, a pot, a PC
    seen = picture(eye, things) * scale
    ranges = eye.things(*eye.distances(seen, 0.0, 0.50), 0.20)
    ahead, pot, pc = (round((math.degrees(math.atan2(left, 1.0)) + 26) / 2)
                      for left in (0, 0.3, -0.3))
    assert ranges[ahead] == pytest.approx(1.0, abs=0.07)
    assert ranges[pc] == pytest.approx(1.04, abs=0.07)
    assert np.isinf(ranges[[2, pot - 1, pot, pot + 1, 24]]).all()     # nor the tabletop


@pytest.mark.parametrize('height, pitch', [(0.50, 0), (0.60, 0), (0.50, -8)])
def test_the_tabletop_is_not_a_wall(depth, height, pitch):
    eye = depth.Depth(None, Camera(CONFIG / 'tello_front_960x720.yaml', CAMERA_TILT))
    rays = camera_to_body(eye.rays, eye.tilt + math.radians(pitch))
    with np.errstate(divide='ignore'):
        seen = np.where(rays[2] < 0, height / -rays[2], (0.70 - height) / rays[2])
    rise = rays[2] / rays[0] * 1.1 + height         # how high each point is, 1.1 m ahead
    edge = (rise > 0.70) & (rise < 0.74)
    seen = np.where(edge, 1.1 / rays[0], np.minimum(seen, 6 / rays[0]))       # its front edge
    seen = np.where((seen * rays[0] < 1.1) & (rays[2] > 0), 6 / rays[0], seen)
    things = eye.things(*eye.distances(seen, math.radians(pitch), height), 0.70 - height)
    assert np.isinf(things).all()


def tag_picture(camera, tags):
    """Draw tags that face a level camera without distortion: (id, size, distance, left, up)."""
    from navigation.poles import DICT
    picture = np.full((camera.height, camera.width), 255, np.uint8)
    for number, size, distance, left, up in tags:
        tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), number, 240)
        h = size / 2
        corners = [(x, y, distance) for x, y in
                   ((-left - h, -up - h), (-left + h, -up - h),
                    (-left + h, -up + h), (-left - h, -up + h))]
        at = (np.array(corners) / distance @ camera.K.T)[:, :2].astype(np.float32)
        square = np.array([[0, 0], [240, 0], [240, 240], [0, 240]], np.float32)
        cv2.warpPerspective(tag, cv2.getPerspectiveTransform(square, at),
                            (camera.width, camera.height), picture, flags=cv2.INTER_AREA,
                            borderMode=cv2.BORDER_TRANSPARENT)
    return cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize('distance, tags, size', [
    (2.0, {44: 0.17, 74: 0.05}, 0.17),      # both in the picture: the big one counts
    (2.0, {74: 0.05}, 0.05),                # each has its own size, so the distance is right
    (0.5, {44: 0.17, 74: 0.05}, 0.05),      # too close: the big one is cut off
])
def test_a_leg_can_have_tags_of_different_sizes(distance, tags, size):
    from navigation.poles import PoleDetector, TAG_OUT
    camera = Camera(CONFIG / 'tello_front_960x720.yaml', 0.0)
    camera.dist = np.zeros(5)
    up = {44: 0.15, 74: 0.0}                # the small one hangs lower
    site = SimpleNamespace(tags={44: ('A', 0.17), 74: ('A', 0.05)})
    finder = PoleDetector(camera, site)
    poles = finder.find(tag_picture(
        camera, [(number, side, distance, 0.05, up[number]) for number, side in tags.items()]), 0)
    assert list(poles) == ['A']
    assert poles['A'].distance == pytest.approx(math.hypot(distance + TAG_OUT, 0.05), rel=0.03)
    width = np.ptp(poles['A'].outline[:, 0])
    assert width == pytest.approx(camera.K[0, 0] * size / distance, rel=0.05)


def test_the_drone_is_never_told_a_speed_that_it_ignores():
    node = pytest.importorskip('navigation.node')
    sent = []
    mission = SimpleNamespace(
        speed=np.zeros(2), dry=False, cmd_vel=SimpleNamespace(publish=sent.append),
        site=SimpleNamespace(altitude=0.85),
        altitude=SimpleNamespace(climb=lambda altitude: 0.0, height=lambda: 0.85))
    # as it hung for 45 s short of the gate on the flight of 2026-12-14
    for forward, left in ((0.08, 0.15), (0.08, -0.02), (0.02, 0.02), (1.0, 0.06)):
        node.Mission.steer(mission, forward, left, 0.0)
        for told, error in ((sent[-1].linear.x, forward), (sent[-1].linear.y, left)):
            assert told == 0 if abs(error) < MARGIN / 2 else told * error > 0
            assert told == 0 or abs(told) >= MIN_SPEED


def test_the_order_in_words():
    assert words((None, 0.4, 0.02, 0.0, 0.1)) == 'FORWARD 0.40 m'
    assert words((None, 0.4, -0.2, -0.1, 0.0)) == 'DOWN 0.10 m + FORWARD 0.40 m + RIGHT 0.20 m'
    assert words((None, 0.4, 0.0, 0.0, math.radians(40))) == 'TURN LEFT 40 deg'
    assert words((None, 0.0, 0.0, 0.0, 0.0)) == 'STAY'
    assert around('obstacle', 0.8, 0.0, 1.0) == 'obstacle 0.8 m ahead: go around it on the left'
    assert around('leg', 0.5, math.radians(-95), -1.0) == \
        'leg 0.5 m right: go around it on the right'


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


@pytest.mark.parametrize('table', [True, False])
@pytest.mark.parametrize('there, went_to', [
    ([True, True, True], [1]),          # only the closest
    ([True, False, True], [1, 0]),      # the closest is not there: the next one
    ([False, False, False], [1, 0]),
])
def test_search_hovers_over_the_closest_pot_and_comes_home(monkeypatch, table, there, went_to):
    from navigation.mission import search
    pots = [SimpleNamespace(point=np.array(point), sure=lambda sure=sure: sure)
            for point, sure in (((2.0, 0.0), True), ((-1.0, 0.5), True), ((0.9, 0.0), False))]
    did = []

    def find_table(mission):
        if not table:
            raise NoTable('no table found')

    def visit(mission, pot):
        number = next(k for k, other in enumerate(pots) if other is pot)
        did.append(number)
        return there[number]

    monkeypatch.setattr(search, 'takeoff', lambda mission: did.append('takeoff'))
    monkeypatch.setattr(search, 'find_table', find_table)
    monkeypatch.setattr(search, 'look_for_pot', lambda mission, done: None)
    monkeypatch.setattr(search, 'visit', visit)
    monkeypatch.setattr(search, 'go_home', lambda mission: did.append('home'))
    search.search_mode(SimpleNamespace(
        pots=pots, localizer=SimpleNamespace(x=np.zeros(3)), say=lambda text: None,
        count_publishers=lambda topic: 1))
    assert did == ['takeoff', *went_to, 'home']
