import math

from driver.helper import parse_state
from driver.video import VideoReceiver
import rclpy
from rclpy.executors import MultiThreadedExecutor

from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from interfaces.msg import State 
from interfaces.srv import Command
from std_srvs.srv import Trigger
from driver.link import BLOCKED_REPLY, TelloLink
import time
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from geometry_msgs.msg import Twist
import numpy as np

LOW_BATTERY = 20
LOW_BATTERY_READINGS = 3
BATTERY_STALE = 2.0  # s; older state means we don't know the battery
REPLY_MARGIN = 5.0 
# s on top of a go's flight time: speeding up, slowing down, settling


def reply_timeout(cmd):
    # since tello only replies cmd once it's done
    parts = cmd.split()
    if len(parts) == 5 and parts[0] == 'go':
        try:
            x, y, z, speed = (float(p) for p in parts[1:])
        except ValueError:
            pass
        else:
            # cm and cm/s; the Tello's minimum speed is 10
            return math.hypot(x, y, z) / max(speed, 10.0) + REPLY_MARGIN
    return 3.0 if cmd.endswith('?') else 10.0


class Driver(Node):

    def __init__(self):
        super().__init__('driver')
        self.battery = None
        self.battery_time = None
        self.sdk_up = False
        self.landing = False
        self.height = 0.0
        self.low_count = 0
        self.last_rc_sent = None
        self.link = TelloLink(on_state=self.on_state, on_reply=self.on_reply,
                              on_send=self.on_send)

        # handlers
        self.create_timer(1.0, self.battery_check)
        self.pub_state = self.create_publisher(State, '/drone/state', 10)
        self.create_service(Trigger, '/drone/start', self.on_start)
        self.create_service(Command, '/drone/command', self.on_command, callback_group=ReentrantCallbackGroup() )
        # cmd_vel -> rc
        self.declare_parameter('rc_per_mps', 100.0)
        self.declare_parameter('rc_per_radps', 60.0)
        self.declare_parameter('cmd_vel_timeout', 0.3)
        self.last_vel_time = None
        # own group: cmd_vel and the watchdog never wait behind keepalive, and never run at once
        rc_group = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Twist, '/tello/cmd_vel', self.on_cmd_vel, 10,
                                 callback_group=rc_group)
        self.create_timer(0.1, self.rc_watchdog, callback_group=rc_group)
        # for camera stream from drone
        self.pub_image = self.create_publisher(Image, '/drone/front', 1)
        self.video = VideoReceiver(on_frame=self.on_frame)
        self.get_logger().info('Initialization complete waiting on /drone/start.')


    def on_state(self, text, stamp):
        state = parse_state(text)
        self.battery = state['battery']
        self.battery_time = stamp
        self.height = state['height']
        msg = State()
        msg.header.stamp = Time(nanoseconds=int(stamp * 1e9)).to_msg()
        for name, value in state.items():
            setattr(msg, name, value)
        self.pub_state.publish(msg)

    def on_reply(self, text):
        self.get_logger().info(f'Tello replied {text!r} (to land/emergency, or late)')

    def on_send(self, cmd):
        # everything sent to drone get's logged here
        log = self.get_logger()
        if cmd.startswith('rc '):
            if cmd == self.last_rc_sent:
                log.debug(f'sent: {cmd}')
                return
            self.last_rc_sent = cmd
            a, b, c, d = cmd.split()[1:]
            log.info(f'sent: {cmd}  (right {a}, forward {b}, up {c}, turn cw {d})')
        elif cmd == 'battery?':
            log.debug(f'sent: {cmd}')
        else:
            log.info(f'sent: {cmd}')

    def on_start(self, request, response):
        reply = self.link.send('command', timeout=2.0)
        if reply == 'ok':
            self.link.send('streamon', timeout=2.0)
            self.sdk_up = True
            self.link.ready = True
        response.success = reply == 'ok'
        response.message = reply or f'no reply from Tello at {self.link.addr[0]} (check Wi-Fi?)'
        self.get_logger().info(f'start: {response.message}')

        return response

    def takeoff_refusal(self):
        # the in-flight lockout needs 3 s of readings; check the 10 Hz state stream here instead
        if self.link.locked_out:
            return BLOCKED_REPLY
        if (self.battery is None or self.battery_time is None
                or time.time() - self.battery_time > BATTERY_STALE):
            return 'refused: battery unknown (no state from Tello)'
        if self.battery < LOW_BATTERY:
            return f'refused: battery {self.battery}% < {LOW_BATTERY}%'
        return None

    def on_command(self, request, response):
        cmd = request.command.strip()
        word = cmd.split()[0] if cmd else ''
        if word in ('land', 'emergency'):
            self.landing = True
            # to stop watchdog from sending rc
            self.last_vel_time = None
        elif word == 'takeoff':
            refusal = self.takeoff_refusal()
            if refusal:
                response.success = False
                response.reply = refusal
                self.get_logger().warning(f'command {cmd!r} -> {refusal}')
                return response
            self.landing = False
        if word in ('stop', 'land', 'emergency'):
            response.success = self.link.send_urgent(cmd)
            response.reply = 'sent' if response.success else BLOCKED_REPLY
            if word == 'stop':
                self.last_vel_time = None
                self.link.send_rc(0, 0, 0, 0)
        else:
            reply = self.link.send(cmd, timeout=reply_timeout(cmd))
            refused = reply is None or reply.startswith(('error', 'unknown command', 'interrupted'))
            response.success = reply == 'ok' or (cmd.endswith('?') and not refused)
            response.reply = reply or 'no reply (timeout)'
        self.get_logger().info(f'command {cmd!r} -> {response.reply}')
        return response

    
    def on_cmd_vel(self, msg):
        if self.landing or not self.link.ready:
            # the gamepad repeats at 20 Hz while LB is held
            # so we don't log every message
            self.get_logger().info(
                f'cmd_vel ignored, drone is {"landing" if self.landing else "not ready"}',
                throttle_duration_sec=2.0)
            return
        k = self.get_parameter('rc_per_mps').value
        k_yaw = self.get_parameter('rc_per_radps').value

        def stick(value):
            return int(max(-100, min(100, round(value))))

        # ROS: x forward, y left, z up, yaw CCW.  Tello rc: a right, b forward, c up, d yaw CW.
        self.link.send_rc(stick(-k * msg.linear.y), stick(k * msg.linear.x),
                          stick(k * msg.linear.z), stick(-k_yaw * msg.angular.z))
        self.last_vel_time = time.time()

    def rc_watchdog(self):
        # rc cmds are sticky so this stops the drone's movement when rc cmds stops
        timeout = self.get_parameter('cmd_vel_timeout').value
        if self.last_vel_time is not None and time.time() - self.last_vel_time > timeout:
            self.link.send_rc(0, 0, 0, 0)
            self.last_vel_time = None
            self.get_logger().info(f'no cmd_vel for {timeout} s: sent rc 0 0 0 0')


    def battery_check(self):
        # this works as battery check as well as keepalive signal to drone
        if not self.sdk_up:
            return
        battery = self.link.send('battery?', timeout=1.0)
        self.get_logger().debug(f'keepalive: battery? -> {battery}')
        # battery is None on a timeout so battery digit check 
        if self.link.locked_out or not (battery and battery.isdigit()):
            return
        self.low_count = self.low_count + 1 if int(battery) < LOW_BATTERY else 0
        if self.low_count >= LOW_BATTERY_READINGS:
            self.link.locked_out = True
            self.get_logger().warning(
                f'battery {battery}% < {LOW_BATTERY}%: locked out, only land/emergency/stop')

    def on_frame(self, frame, stamp):
        if self.pub_image.get_subscription_count() == 0:
            return
        img = np.ascontiguousarray(frame.to_ndarray(format='bgr24'))
        msg = Image()
        msg.header.stamp = Time(nanoseconds=int(stamp * 1e9)).to_msg()
        msg.header.frame_id = 'front'
        msg.height, msg.width = img.shape[:2]
        msg.encoding = 'bgr8'
        msg.step = msg.width * 3
        msg.data.frombytes(img)
        self.pub_image.publish(msg)


def main():
    rclpy.init()
    node = Driver()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.sdk_up = False
        node.video.close()
        node.link.close()
        node.destroy_node()
        rclpy.try_shutdown() 