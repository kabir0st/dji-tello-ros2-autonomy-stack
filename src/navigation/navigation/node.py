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
SEARCH_AFTER_S = 2.0
DT = 0.1
# s to wait after a Tello command: 
# drone steady so late video can caught up
WAIT_FOR = 0.5
SEARCH_STEP_DEG = 30
KP = 0.3
KP_SIDE = 0.7
KP_YAW = 1.8
KP_Z = 0.5
# for breaking
KB = 1.0
MAX_SPEED = 0.2
KEEP_DISTANCE = 1.3
FONT = cv2.FONT_HERSHEY_SIMPLEX

# this is just assumption
CAMERA_TILT = math.radians(12)


class Stop(Exception):
    """n was pressed: stop the mission, the drone hovers."""


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotate(xy, angle):
    # ⎡x_map⎤   ⎡cos θ  −sin θ⎤ ⎡vx⎤
    # ⎣y_map⎦ = ⎣sin θ   cos θ⎦ ⎣vy⎦
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def camera_to_body(t, tilt):
    # taking the camera tilt angle and rotating whole view by it
    c, s = math.cos(tilt), math.sin(tilt)
    return np.array([c * t[2] - s * t[1], -t[0], -s * t[2] - c * t[1]])


def limit(speed):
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
        self.speed = np.zeros(2)

        self.marker_normal = None
        self.pitch = 0.0

        self.create_subscription(State, '/drone/state', self.on_state, 10)
        self.create_subscription(Image, '/drone/front', self.on_image, 1)
        self.cmd_vel = self.create_publisher(Twist, '/tello/cmd_vel', 10)
        self.command = self.create_client(Command, '/drone/command')
        self.marker_pub = self.create_publisher(PointStamped, '/mission/marker', 10)
        self.mission_view_pub = self.create_publisher(Image, '/mission/view', 1)
        self.create_service(Trigger, '/mission/start', self.on_start)
        self.create_service(Trigger, '/mission/stop', self.on_stop)
        self.create_service(Trigger, '/mission/home', self.on_home)
        self.say('ready: press m')

    def on_state(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        dt = stamp - self.state_time if self.state_time else 0.0
        self.state_time, self.yaw = stamp, msg.yaw
        self.speed = np.array([msg.vgx, msg.vgy])
        self.pos += rotate((msg.vgx, msg.vgy), self.heading()) * dt
        self.pitch = msg.pitch

    def on_image(self, msg):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        found = self.aruco_detector.find(img)
        if found is not None:
            self.marker, self.marker_normal, self.marker_time = found[0], found[3], time.time()
            p = PointStamped(header=msg.header)
            p.point.x, p.point.y, p.point.z = map(float, found[0])
            self.marker_pub.publish(p)
        if self.mission_view_pub.get_subscription_count() > 0:
            self.send_mission_frame(self.draw(img.copy(), found))

    def draw(self, img, found):
        marker_id = found[2] if found else None
        if found is not None:
            t, box = found[0], found[1]
            d = self.aruco_detector
            cv2.polylines(img, [box.astype(np.int32)], True, (0, 255, 0), 2)
            px, _ = cv2.projectPoints(t.reshape(1, 3), np.zeros(3), np.zeros(3), d.K, d.dist)
            u, v = px.ravel().astype(int)
            cv2.circle(img, (u, v), 6, (0, 0, 255), -1)
            cv2.putText(img, f'{t[2]:.2f} m, up { camera_to_body(t, self.pitch+CAMERA_TILT)[2]:+.2f}', (u + 10, v), FONT, 0.7,
                        (0, 0, 255), 2)
        x, y = self.pos
        cv2.putText(img, f'{self.status} | id: {marker_id} | pos {x:+.2f} {y:+.2f} m', (10, 30), FONT, 0.7,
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
            self.say('stopped: hovering')
        except RuntimeError as error:
            self.say(f'{error}: landing')
            self.command.call_async(Command.Request(command='land'))
        finally:
            self.running = False

    def mission(self):
        """Take off, search, fly to the marker and stay with it until h, fly home."""
        self.call('takeoff')
        # the map starts here; [:] keeps the array on_state adds to
        self.pos[:] = 0  
        # and x = the way the drone faces now
        self.yaw0 = self.yaw
        if not self.search():
            return
        while not self.home_requested:
            # marker gone for a while: look around again instead of hovering for ever
            if time.time() - self.marker_time > SEARCH_AFTER_S and not self.search():
                return
            self.follow()
            self.sleep(DT)
        self.hover()
        # stand still before the Tello moves that fly home
        self.sleep(WAIT_FOR) 
        self.go_home()

    def search(self):
        """Turn in steps until a marker shows. False when a full turn shows none."""
        self.say('search')
        # turn towards the side the marker was last seen on (camera x < 0 = left)
        left = self.marker is not None and self.marker[0] < 0
        step = SEARCH_STEP_DEG if left else -SEARCH_STEP_DEG
        for _ in range(360 // SEARCH_STEP_DEG):
            if self.home_requested:
                return True
            if self.fresh_marker() is not None:
                self.say(f'follow at {KEEP_DISTANCE} m: h = home')
                return True
            self.turn(step)        
        self.say('no marker after a full turn')
        return False

    def turn(self, deg):
        deg = round(deg)
        if deg:
            self.call(f'ccw {deg}' if deg > 0 else f'cw {-deg}')

    def steer(self, target, normal):
        forward, left, up = target
        goal_forward, goal_left, _ = target + KEEP_DISTANCE * normal
        if forward > 1.5:
            # too noisy to correct angle
            goal_left = 0.0
        
        cmd = Twist()
        yaw_error = math.atan2(left, forward)
        distance_margin = 0.1
        side_margin = 0.05
        y_margin = math.radians(5)
        z_margin = 0.05
        # turn first, then fly: flying at a marker off to the side pushes it out of the picture
        facing = abs(yaw_error) < math.radians(15)
        self.get_logger().info(
            f'marker: forward {forward:.2f} left {left:+.2f} up {up:+.2f} m, '
            f'yaw error {math.degrees(yaw_error):+.0f} deg, goal left {goal_left:+.2f} m',
            throttle_duration_sec=1.0)

        if abs(goal_forward) > distance_margin and facing:
            cmd.linear.x = limit(KP * goal_forward)
        if abs(goal_left) > side_margin:
            cmd.linear.y = limit(KP_SIDE*goal_left)
        if abs(up) > z_margin:
            cmd.linear.z = limit(KP_Z * up)
        if abs(yaw_error) > y_margin:
            cmd.angular.z = KP_YAW * yaw_error

        # checking for breaking
        too_fast = self.speed[0] - cmd.linear.x
        if too_fast > 0.1:
            cmd.linear.x = limit(cmd.linear.x - KB * too_fast)
        
        
        self.cmd_vel.publish(cmd)
        return (abs(goal_forward) < distance_margin and abs(goal_left) < side_margin
        and abs(up) < z_margin and abs(yaw_error) < y_margin)
    
    def follow(self):
        t = self.fresh_marker()
        if t is None:
            self.hover()
            return False
        level = CAMERA_TILT + self.pitch
        return self.steer(
            camera_to_body(t, level), camera_to_body(self.marker_normal, level)
        )

    def go_home(self):
        """Turn to face (0, 0), then fly straight there with Tello moves."""
        x, y = self.pos
        cm = round(math.hypot(x, y) * 100)
        self.say(f'home is {cm} cm away')
        min_move = 20
        if cm < min_move:
            return
        self.call(f'speed {round(MAX_SPEED * 100)}')         # Tello moves as slow as ours
        self.turn(math.degrees(wrap(math.atan2(-y, -x) - self.heading())))
        while cm >= min_move:
            step = min(cm, 200)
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
        self.sleep(WAIT_FOR)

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