from collections import deque
from functools import partial
import json
import math
from pathlib import Path
import threading
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
from interfaces.msg import Landmark, LandmarkArray, State
from interfaces.srv import Command
from navigation import topdown
from navigation.altitude import Altitude
from navigation.localizer import Localizer
from navigation.mission.grid import grid_mode
from navigation.mission.search import search_mode
from navigation.occupancy import Occupancy
from navigation.site import Site
from navigation.utils import (brake, DT, GROUND, KP, KP_SIDE, KP_YAW, limit, LOW_BATTERY,
                              MARGIN, MAX_TURN, MIN_SPEED, STEADY_DEG, STEADY_S, Stop,
                              TAG_RANGE, WAIT_FOR, wrap)
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32, String
from std_srvs.srv import Trigger


class Pot:

    def __init__(self, point, top):
        self.point = point       # on the map
        self.top = top           # m above the floor
        self.weight = 0.0
        self.times = 0           # pictures it was seen in
        self.visited = False     # the drone hovered over it, or as close as it could
        self.gone = False        # it was not there when the drone came to look

    def see(self, point, top, distance):
        """Average what was seen: close counts more than far, and new more than old."""
        weight = 1 / distance ** 4
        self.weight = 0.8 * self.weight + weight
        self.point += weight / self.weight * (point - self.point)
        self.top += weight / self.weight * (top - self.top)
        self.times += 1
        self.last = time.time()

    def sure(self):
        return self.times >= 2


class Mission(Node):

    def __init__(self):
        super().__init__('Mission')
        config = Path(get_package_share_directory('navigation')) / 'config'
        self.site = Site(config / 'site.yaml')
        # dry run (dry:=true): nothing is sent to the drone, you carry it by hand
        self.dry = self.declare_parameter('dry', False).value
        self.yaw = None            # rad, counter-clockwise +, from the Tello
        self.speed = np.zeros(2)   # m/s (forward, left), from the Tello
        self.state_time = None     # time of the last state message
        self.low_battery = 0       # state messages in a row with the battery too low
        self.things_time = 0.0     # time of the last picture checked for things in the way
        self.restart()
        self.status = 'idle'
        self.running = False
        self.stop_requested = False

        self.create_subscription(State, '/drone/state', self.on_state, 10)
        self.create_subscription(LandmarkArray, '/perception/landmarks', self.on_legs, 10)
        self.create_subscription(LaserScan, '/perception/things', self.on_things, 1)
        self.create_subscription(Float32, '/perception/height', self.on_height_from_top, 1)
        self.create_subscription(LandmarkArray, '/perception/pots', self.on_pots, 1)
        self.cmd_vel = self.create_publisher(Twist, '/tello/cmd_vel', 10)
        self.command = self.create_client(Command, '/drone/command')
        self.topdown_pub = self.create_publisher(Image, '/mission/topdown', 1)
        self.pose_pub = self.create_publisher(PoseStamped, '/navigation/pose', 10)
        self.log_pub = self.create_publisher(String, '/mission/log', 10)
        self.create_timer(0.5, self.publish_topdown)
        self.create_service(Trigger, '/mission/grid', partial(self.on_start, grid_mode))
        self.create_service(Trigger, '/mission/search', partial(self.on_start, search_mode))
        self.create_service(Trigger, '/mission/stop', self.on_stop)
        self.say('ready: g = grid mode, s = search mode'
                 + (' | DRY RUN: nothing is sent to the drone' if self.dry else ''))

    def restart(self):
        """Start a new map here: the drone is at its origin and the nose points along x."""
        self.localizer = Localizer(self.site)
        self.altitude = Altitude()
        self.grid = Occupancy()
        self.poses = deque(maxlen=30)     # (stamp, x, y, heading) of the last 3 s
        self.pots = []
        # all on the map, for the steps and the topdown picture
        self.gate = None           # where the drone goes in and out, set by find_table
        self.lanes = []            # (start, end) of each lane in the order to fly them
        self.look = 0.0            # the heading to keep the nose at
        self.height = self.site.altitude      # the height to stay at
        self.target = None         # the point go_to is flying to now
        self.reached = []          # the points go_to has arrived at
        self.trail = []            # where the drone has been

    # ---- what the drone senses

    def on_state(self, msg):
        stamp = seconds(msg.header.stamp)
        dt = 0.0 if self.state_time is None else stamp - self.state_time
        if dt > 0:
            self.localizer.move((msg.vgx, msg.vgy), wrap(msg.yaw - self.yaw), dt,
                                self.drift(msg.tof))
        self.state_time, self.yaw = stamp, msg.yaw
        self.speed = np.array([msg.vgx, msg.vgy])
        self.low_battery = self.low_battery + 1 if msg.battery < LOW_BATTERY else 0
        self.altitude.see_down(msg.tof, msg.vgz * dt)
        self.poses.append((stamp, *self.localizer.x))
        if not self.trail or math.dist(self.localizer.x[:2], self.trail[-1]) > 0.02:
            self.trail.append(self.localizer.x[:2].copy())
        self.publish_pose(msg.header.stamp)
        self.publish_log()

    def pose_at(self, header):
        """Return the pose when a picture was taken, or None if the drone was turning then."""
        stamp = seconds(header.stamp)
        recent = [pose for t, *pose in self.poses if stamp - STEADY_S <= t <= stamp]
        if len(recent) < 3:
            return None
        most = STEADY_DEG * (3 if self.dry else 1)      # a hand shakes more than the drone
        if max(abs(wrap(p[2] - recent[-1][2])) for p in recent) > math.radians(most):
            return None      # the video is late, so the bearings would be off
        return recent[-1]

    def on_legs(self, msg):
        if self.pose_at(msg.header) is not None:
            for leg in msg.landmarks:
                if leg.kind == Landmark.POLE:
                    self.localizer.see(leg.id, leg.range, leg.bearing)

    def on_things(self, msg):
        self.things_time = time.time()
        pose = self.pose_at(msg.header)
        if pose is not None:
            bearings = msg.angle_min + msg.angle_increment * np.arange(len(msg.ranges))
            self.grid.see(pose, bearings, np.array(msg.ranges), msg.range_max)

    def on_height_from_top(self, msg):
        if self.localizer.under_table():
            self.altitude.see_top(msg.data)

    def on_pots(self, msg):
        pose = self.pose_at(msg.header)
        if pose is None:
            return
        for found in msg.landmarks:
            way = pose[2] + found.bearing
            point = pose[:2] + found.range * np.array([math.cos(way), math.sin(way)])
            # the same pot can look 30 % nearer or farther from far away
            same = [pot for pot in self.pots if self.same_place(pot.point, point)
                    or math.dist(pot.point, point) < 0.3 * found.range]
            if same:
                pot = min(same, key=lambda pot: math.dist(pot.point, point))
            else:
                pot = Pot(point, found.height)
                self.pots.append(pot)
            pot.see(point, found.height, found.range)

    def same_place(self, a, b):
        """Return whether two points are too close to tell apart, as unsure as the drone is."""
        return math.dist(a, b) < 2 * MARGIN + self.localizer.unsure()

    def sees_things(self):
        return time.time() - self.things_time < 3

    def drift(self, tof):
        """Return the m/s the drone may move without the Tello seeing it."""
        if self.dry:
            # by hand the Tello reports no speed: while a mode runs it is being carried,
            # so let the legs pull the place along
            return 0.3 if self.running else 0.0
        return 0.04 if tof > GROUND else 0.0      # it drifts only in the air

    def leg_in_reach(self, reach=TAG_RANGE):
        """Return the leg to look at: the farthest one whose tag can be read from here, or None."""
        legs = self.localizer.legs
        away = np.linalg.norm(legs - self.localizer.x[:2], axis=1)
        away[away > reach] = 0       # far is good: there a wrong place turns the nose less wrong
        return legs[away.argmax()] if len(legs) and away.max() > 0.4 else None

    def publish_pose(self, stamp):
        """Publish where the drone is on the map; z is its height above the floor."""
        x, y, heading = self.localizer.x
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = stamp, 'map'
        msg.pose.position.x, msg.pose.position.y = float(x), float(y)
        msg.pose.position.z = float(self.altitude.height() or 0.0)
        msg.pose.orientation.z = math.sin(heading / 2)    # a turn of `heading` about z (up)
        msg.pose.orientation.w = math.cos(heading / 2)
        self.pose_pub.publish(msg)

    def publish_log(self):
        """Publish what the mission knows and wants, for the recorder. Nothing flies from it."""
        place, altitude = self.localizer, self.altitude
        self.log_pub.publish(String(data=json.dumps({
            'status': self.status, 'running': self.running, 'dry': self.dry,
            'place': place.x, 'unsure': place.unsure(), 'legs_used': place.used,
            'height': altitude.height(), 'thing_below': altitude.thing, 'climb_sign': altitude.up,
            'want_height': self.height, 'look': self.look, 'target': self.target,
            'table': place.table, 'gate': self.gate, 'lanes': self.lanes,
            'pots': [vars(pot) for pot in self.pots], 'occupied': self.grid.occupied(),
        }, default=lambda array: array.tolist())))

    def publish_topdown(self):
        if self.yaw is not None and self.topdown_pub.get_subscription_count() > 0:
            self.topdown_pub.publish(to_image(topdown.draw(self), 'topdown'))

    # ---- starting and stopping a mode

    def on_start(self, mode, request, response):
        if self.running:
            response.message = 'a mode is already running: press n first'
        elif self.yaw is None:
            response.message = 'no drone state yet: press Enter in the dashboard first'
        else:
            self.running, self.stop_requested = True, False
            threading.Thread(target=self.run, args=(mode,), daemon=True).start()
            response.success, response.message = True, f'{mode.__name__} started'
        self.get_logger().info(response.message)
        return response

    def on_stop(self, request, response):
        self.stop_requested = True
        response.success, response.message = True, 'stopping: the drone lands'
        return response

    def run(self, mode):
        try:
            mode(self)
        except (Stop, RuntimeError) as error:
            self.say(f'{error}: landing')
            if not self.dry:
                self.command.call_async(Command.Request(command='land'))
        finally:
            self.target = None
            self.running = False

    # ---- helpers for the steps

    def say(self, text):
        self.status = text
        self.get_logger().info(text)

    def call(self, command):
        """Send one Tello command and wait for its answer. A refused command lands the drone."""
        self.check_stop()
        if self.dry:
            self.say(f'by hand: {command}')
        else:
            self.get_logger().info(f'-> {command}')
            future = self.command.call_async(Command.Request(command=command))
            while not future.done():
                time.sleep(DT)
            if not future.result().success:
                raise RuntimeError(f'{command}: {future.result().reply}')
        self.sleep(WAIT_FOR)

    def sleep(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.check_stop()
            time.sleep(DT)

    def check_stop(self):
        if self.stop_requested:
            raise Stop('stopped')
        if time.time() - self.state_time > 2:
            raise RuntimeError('no state from the Tello')      # its place is not known any more
        if self.low_battery > 20 and not self.dry:
            raise RuntimeError('battery low')      # the driver lets it only hover and land now

    def steer(self, forward, left, yaw_error):
        """
        Fly towards a point given as the drone sees it: m forward, m left, rad still to turn.

        The controller tuned on the marker-follow flights, and the climb that holds the height.
        A dry run only hovers.
        """
        cmd = Twist()
        if not self.dry:
            want = np.array([limit(KP * forward), limit(KP_SIDE * left)])
            if abs(yaw_error) > math.radians(15):
                want[:] = 0      # turn first, then fly
            elif 0 < np.linalg.norm(want) < MIN_SPEED:
                want *= MIN_SPEED / np.linalg.norm(want)
            cmd.linear.x = brake(want[0], self.speed[0])
            cmd.linear.y = brake(want[1], self.speed[1])
            cmd.linear.z = self.altitude.climb(self.height)
            if abs(yaw_error) > math.radians(5):
                cmd.angular.z = max(-MAX_TURN, min(MAX_TURN, KP_YAW * yaw_error))
        self.cmd_vel.publish(cmd)


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def to_image(img, frame_id):
    msg = Image()
    msg.header.frame_id = frame_id
    msg.height, msg.width = img.shape[:2]
    msg.encoding = 'bgr8'
    msg.step = msg.width * 3
    msg.data.frombytes(img.tobytes())
    return msg


def main():
    rclpy.init()
    node = Mission()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    rclpy.try_shutdown()
