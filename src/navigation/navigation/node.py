from collections import deque
from functools import partial
import math
from pathlib import Path
import threading
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
from interfaces.msg import Landmark, LandmarkArray, State
from interfaces.srv import Command
from navigation import topdown
from navigation.localizer import Localizer
from navigation.mission.grid import grid_mode
from navigation.mission.search import search_mode
from navigation.site import Site
from navigation.utils import DT, rotate, STEADY_DEG, STEADY_S, Stop, WAIT_FOR, wrap
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger


class Mission(Node):

    def __init__(self):
        super().__init__('Mission')
        config = Path(get_package_share_directory('navigation')) / 'config'
        self.site = Site(config / 'site.yaml')
        self.yaw = None            # rad, counter-clockwise +, from the Tello
        self.yaw0 = 0.0            # yaw at take-off = the take-off frame's x axis
        self.pos = np.zeros(2)     # drone (x, y) in the take-off frame, from the Tello's speed
        self.state_time = None     # time of the last state message
        self.yaws = deque(maxlen=30)     # (stamp, yaw) of the last 3 s, to date a frame's yaw
        self.localizer = Localizer(self.site)
        self.home = None           # the take-off spot in table coordinates, set by find_table
        self.status = 'idle'
        self.running = False
        self.stop_requested = False

        self.create_subscription(State, '/drone/state', self.on_state, 10)
        self.create_subscription(LandmarkArray, '/perception/landmarks', self.on_landmarks, 10)
        self.cmd_vel = self.create_publisher(Twist, '/tello/cmd_vel', 10)
        self.command = self.create_client(Command, '/drone/command')
        self.topdown_pub = self.create_publisher(Image, '/mission/topdown', 1)
        self.pose_pub = self.create_publisher(PoseStamped, '/navigation/pose', 10)
        self.create_timer(0.5, self.publish_topdown)
        self.create_service(Trigger, '/mission/grid', partial(self.on_start, grid_mode))
        self.create_service(Trigger, '/mission/search', partial(self.on_start, search_mode))
        self.create_service(Trigger, '/mission/stop', self.on_stop)
        self.say('ready: g = grid mode, s = search mode')

    # ---- where the drone is

    def on_state(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        dt = stamp - self.state_time if self.state_time else 0.0
        self.state_time, self.yaw = stamp, msg.yaw
        self.yaws.append((stamp, msg.yaw))
        self.pos += rotate((msg.vgx, msg.vgy), self.heading()) * dt
        self.publish_pose(msg.header.stamp)

    def on_landmarks(self, msg):
        """Turn each leg in a picture into a point in the take-off frame; fit the table."""
        yaw = self.steady_yaw(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        if yaw is None:
            return      # turning: the video is late, so the bearings would be off
        sightings = {}
        for landmark in msg.landmarks:
            if landmark.kind == Landmark.POLE:
                way = yaw - self.yaw0 + landmark.bearing
                sightings[landmark.id] = self.pos + landmark.range * np.array(
                    [math.cos(way), math.sin(way)])
        self.localizer.see(sightings)

    def steady_yaw(self, stamp):
        """Yaw when a frame was taken, or None if the drone was turning then."""
        recent = [yaw for t, yaw in self.yaws if stamp - STEADY_S <= t <= stamp]
        if len(recent) < 3:
            return None
        if max(abs(wrap(yaw - recent[-1])) for yaw in recent) > math.radians(STEADY_DEG):
            return None
        return recent[-1]

    def heading(self):
        return wrap(self.yaw - self.yaw0)

    def publish_pose(self, stamp):
        """Publish where the drone is under the table: x, y and heading in table coordinates."""
        pose = self.localizer.pose(self.pos, self.heading())
        if pose is None:
            return      # the table is not found yet
        x, y, heading = pose
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = stamp, 'table'
        msg.pose.position.x, msg.pose.position.y = x, y
        msg.pose.orientation.z = math.sin(heading / 2)    # a turn of `heading` about z (up)
        msg.pose.orientation.w = math.cos(heading / 2)
        self.pose_pub.publish(msg)

    def publish_topdown(self):
        if self.yaw is None or self.topdown_pub.get_subscription_count() == 0:
            return
        pose = self.localizer.pose(self.pos, self.heading())
        where = 'drone not placed yet' if pose is None else (
            f'drone at {pose[0]:+.2f} {pose[1]:+.2f} m, {math.degrees(pose[2]):+.0f} deg')
        img = topdown.draw(self.site, self.pos, self.heading(), self.localizer.table,
                           self.localizer.seen, f'{self.localizer.note} | {where}')
        self.topdown_pub.publish(to_image(img, 'topdown'))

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
        response.success, response.message = True, 'stopping: the drone hovers'
        return response

    def run(self, mode):
        try:
            mode(self)
        except Stop:
            self.hover()
            self.say('stopped: hovering')
        except RuntimeError as error:
            self.say(f'{error}: landing')
            self.command.call_async(Command.Request(command='land'))
        finally:
            self.running = False

    # ---- helpers for the steps

    def say(self, text):
        self.status = text
        self.get_logger().info(text)

    def call(self, command):
        """Send one Tello command and wait for its answer. A refused command lands the drone."""
        self.check_stop()
        self.get_logger().info(f'-> {command}')
        future = self.command.call_async(Command.Request(command=command))
        while not future.done():
            time.sleep(DT)
        if not future.result().success:
            raise RuntimeError(f'{command}: {future.result().reply}')
        self.sleep(WAIT_FOR)

    def turn(self, deg):
        deg = round(deg)
        if deg:
            self.call(f'ccw {deg}' if deg > 0 else f'cw {-deg}')

    def sleep(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.check_stop()
            time.sleep(DT)

    def check_stop(self):
        if self.stop_requested:
            raise Stop()

    def hover(self):
        self.cmd_vel.publish(Twist())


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
