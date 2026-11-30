import math
import threading
import time

import cv2
from geometry_msgs.msg import PointStamped, Twist
from interfaces.msg import State
from interfaces.srv import Command
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from navigation.aruco_detect import MarkerDetector

LOST_S = 0.5
DT = 0.1
# s to wait after a Tello command: drone steady, late video caught up
SETTLE_S = 1.0 
SEARCH_STEP_DEG = 30
KP = 0.7
KP_YAW = 1.2
MAX_SPEED = 0.3
CLOSE = 0.3
APPROACH_M = 0.3
MIN_MOVE_CM = 20
MAX_MOVE_CM = 100
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Stop(Exception):
    """n was pressed: stop the mission, the drone hovers."""


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotate(xy, angle):
    """Turn a 2D vector by angle (rad, counter-clockwise)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def camera_to_body(t):
    """Camera (x right, y down, z forward) -> drone body (x forward, y left, z up)."""
    return np.array([t[2], -t[0], -t[1]])


def limit(speed):
    """Keep a speed within +-MAX_SPEED."""
    return max(-MAX_SPEED, min(MAX_SPEED, speed))


class Mission(Node):

    def __init__(self):
        super().__init__('Mission')
        self.aruco_detector = MarkerDetector()
        self.yaw = None            # rad, counter-clockwise +, from the Tello
        self.yaw0 = 0.0            # yaw at take-off = the map's x axis
        self.pos = np.zeros(2)     # drone (x, y) on the map, added up from the Tello's speed
        self.state_time = None     # time of the last state message
        self.marker = None    
        self.marker_time = 0.0
        self.status = 'idle'
        self.running = False
        self.stop_requested = False
        self.home_requested = False

        self.create_subscription(State, '/drone/state', self.on_state, 10)
        self.create_subscription(Image, '/drone/front', self.on_image, 1)
        self.cmd_vel = self.create_publisher(Twist, '/tello/cmd_vel', 10)
        self.command = self.create_client(Command, '/drone/command')
        self.marker_pub = self.create_publisher(PointStamped, '/mission/marker', 10)
        self.mission_view_pub = self.create_publisher(Image, '/mission/view', 1)
        self.create_service(Trigger, '/mission/start', self.on_start)
        self.create_service(Trigger, '/mission/stop', self.on_stop)
        self.create_service(Trigger, '/mission/home', self.on_home)
        self.say('ready: press m in the dashboard to start the mission')

    def on_state(self, msg):
        """10 times a second: the heading, and the position = position + speed x time."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        dt = stamp - self.state_time if self.state_time else 0.0
        self.state_time, self.yaw = stamp, msg.yaw
        self.pos += rotate((msg.vgx, msg.vgy), self.heading()) * dt

    def on_image(self, msg):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        found = self.aruco_detector.find(img)
        if found is not None:
            self.marker, self.marker_time = found[0], time.time()
            p = PointStamped(header=msg.header)
            p.point.x, p.point.y, p.point.z = map(float, found[0])
            self.marker_pub.publish(p)
        if self.mission_view_pub.get_subscription_count() > 0:
            self.send_mission_frame(self.draw(img.copy(), found))

    def draw(self, img, found):
        if found is not None:
            t, box = found
            d = self.aruco_detector
            cv2.polylines(img, [box.astype(np.int32)], True, (0, 255, 0), 2)
            px, _ = cv2.projectPoints(t.reshape(1, 3), np.zeros(3), np.zeros(3), d.K, d.dist)
            u, v = px.ravel().astype(int)
            cv2.circle(img, (u, v), 6, (0, 0, 255), -1)
            cv2.putText(img, f'{t[2]:.2f} m', (u + 10, v), FONT, 0.7, (0, 0, 255), 2)
        x, y = self.pos
        cv2.putText(img, f'{self.status} | pos {x:+.2f} {y:+.2f} m', (10, 30), FONT, 0.7,
                    (0, 255, 255), 2)
        return img

    def send_mission_frame(self, img):
        msg = Image()
        msg.header.frame_id = 'front'
        msg.height, msg.width = img.shape[:2]
        msg.encoding = 'bgr8'
        msg.step = msg.width * 3
        msg.data.frombytes(img)
        self.mission_view_pub.publish(msg)

    def say(self, text):
        self.status = text
        self.get_logger().info(text)

    def on_start(self, request, response):
        if self.running:
            response.message = 'mission already running: press n first'
        elif self.yaw is None:
            response.message = 'no drone state yet: press Enter in the dashboard first'
        else:
            self.running, self.stop_requested, self.home_requested = True, False, False
            threading.Thread(target=self.mission_loop, daemon=True).start()
            response.success, response.message = True, 'mission started'
        self.get_logger().info(response.message)
        return response

    def on_stop(self, request, response):
        self.stop_requested = True
        response.success, response.message = True, 'mission stopping: the drone hovers'
        return response

    def on_home(self, request, response):
        self.home_requested = True
        response.success, response.message = True, 'going home'
        return response

    def mission_loop(self):
        try:
            self.mission()
            self.call('land')
            self.say('mission done')
        except Stop:
            self.hover()
            self.say('stopped: hovering (gamepad, or l to land)')
        except RuntimeError as error:
            self.say(f'{error}: landing')
            self.command.call_async(Command.Request(command='land'))
        finally:
            self.running = False

    def mission(self):
        """Take off, search, fly to the marker and stay with it until h, fly home."""
        self.call('takeoff')
        self.pos[:] = 0                # the map starts here; [:] keeps the array on_state adds to
        self.yaw0 = self.yaw           # and x = the way the drone faces now
        if self.search() is None:
            self.say('no marker after a full turn')
            return
        self.say(f'follow at {APPROACH_M} m: h = home')
        while not self.home_requested:
            self.follow(APPROACH_M)
            self.sleep(DT)
        self.hover()
        # stand still before the Tello moves that fly home
        self.sleep(SETTLE_S) 
        self.go_home()

    def search(self):
        self.say('search')
        for _ in range(360 // SEARCH_STEP_DEG):
            t = self.fresh_marker()
            if t is not None:
                return t
            self.turn(-SEARCH_STEP_DEG)
        return None

    def turn(self, deg):
        deg = round(deg)
        if deg:
            self.call(f'ccw {deg}' if deg > 0 else f'cw {-deg}')

    def steer(self, target, distance):
        """One control step: face the target, match its height, stay `distance` m from it.
        target = (forward, left, up) in metres, seen from the drone. True when it is there.
        """
        forward, left, up = target
        cmd = Twist()
        cmd.linear.x = limit(KP * (forward - distance))      # too far: fly forward
        cmd.linear.z = limit(KP * up)                        # target higher: climb
        cmd.angular.z = KP_YAW * math.atan2(left, forward)   # target to the left: turn left
        self.cmd_vel.publish(cmd)
        return abs(forward - distance) < CLOSE and abs(left) < CLOSE and abs(up) < CLOSE

    def follow(self, distance):
        """One control step on the marker. Without a fresh reading: hover, never fly blind."""
        t = self.fresh_marker()
        if t is None:
            self.hover()
            return False
        return self.steer(camera_to_body(t), distance)

    def go_home(self):
        """Turn to face (0, 0), then fly straight there with Tello moves."""
        x, y = self.pos
        cm = round(math.hypot(x, y) * 100)
        self.say(f'home is {cm} cm away')
        if cm < MIN_MOVE_CM:
            return
        self.call(f'speed {round(MAX_SPEED * 100)}')         # Tello moves as slow as ours
        self.turn(math.degrees(wrap(math.atan2(-y, -x) - self.heading())))
        while cm >= MIN_MOVE_CM:
            step = min(cm, MAX_MOVE_CM)
            self.call(f'forward {step}')
            cm -= step

    def call(self, command):
        self.check_stop()
        self.get_logger().info(f'-> {command}')
        future = self.command.call_async(Command.Request(command=command))
        while not future.done():
            time.sleep(DT)
        if not future.result().success:
            raise RuntimeError(f'{command}: {future.result().reply}')
        self.sleep(SETTLE_S)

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

    def fresh_marker(self):
        return self.marker if time.time() - self.marker_time < LOST_S else None

    def heading(self):
        return wrap(self.yaw - self.yaw0)
        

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