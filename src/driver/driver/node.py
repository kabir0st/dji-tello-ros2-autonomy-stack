from driver.helper import parse_state
import rclpy
from rclpy.executors import MultiThreadedExecutor

from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from interfaces.msg import State 
from std_srvs.srv import Trigger
from driver.link import BLOCKED_REPLY, TelloLink
import time
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from geometry_msgs.msg import Twist

class Driver(Node):

    def __init__(self):
        super().__init__('driver')
        self.battery = None
        self.sdk_up = False
        self.landing = False
        self.height = 0.0
        self.low_count = 0
        self.create_timer(1.0, self.battery_check)
        self.link = TelloLink(on_state=self.on_state, on_reply=self.on_reply)
        self.pub_state = self.create_publisher(State, '/drone/state', 10)
        self.create_service(Trigger, '/drone/start', self.on_start)

        # cmd_vel -> rc. The scales don't need to be exact for a closed loop
        # the drone responds. Stick values are -100..100.
        self.declare_parameter('rc_per_mps', 100.0)
        self.declare_parameter('rc_per_radps', 60.0)
        self.last_vel_time = None
        # own group: cmd_vel and the watchdog never wait behind keepalive, and never run at once
        rc_group = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Twist, '/tello/cmd_vel', self.on_cmd_vel, 10,
                                 callback_group=rc_group)
        self.create_timer(0.1, self.rc_watchdog, callback_group=rc_group)


    def on_state(self, text, stamp):
        state = parse_state(text)
        self.battery = state['battery']
        self.height = state['height']
        msg = State()
        msg.header.stamp = Time(nanoseconds=int(stamp * 1e9)).to_msg()
        for name, value in state.items():
            setattr(msg, name, value)
        self.pub_state.publish(msg)

    def on_reply(self, text):
        self.get_logger().info(f'Tello replied {text!r} (to land/emergency, or late)')

    def on_start(self, request, response):
        reply = self.link.send('command', timeout=2.0)
        if reply == 'ok':
            self.link.send('streamon', timeout=2.0)
            self.sdk_up = True
        response.success = reply == 'ok'
        response.message = reply or f'no reply from Tello at {self.link.addr[0]} (check Wi-Fi?)'
        self.get_logger().info(f'start: {response.message}')
        return response

    def on_command(self, request, response):
        cmd = request.command.strip()
        word = cmd.split()[0] if cmd else ''
        if word in ('land', 'emergency'):
            self.landing = True
            # to stop watchdog from sending rc
            self.last_vel_time = None
        elif word == 'takeoff':
            self.landing = False
        if word in ('stop', 'land', 'emergency'):
            response.success = self.link.send_urgent(cmd)
            response.reply = 'sent' if response.success else BLOCKED_REPLY
        else:
            reply = self.link.send(cmd)
            refused = reply is None or reply.startswith(('error', 'unknown command'))
            response.success = reply == 'ok' or (cmd.endswith('?') and not refused)
            response.reply = reply or 'no reply (timeout)'
        self.get_logger().info(f'command {cmd!r} -> {response.reply}')
        return response

    def on_cmd_vel(self, msg):
        if self.landing or not self.link.drone_ready:
            self.get_logger().info(f'Vel msg ignored, drone is {"landing" if self.landing else "not ready."} ')
            return
        k = self.get_parameter('rc_per_mps').value
        k_yaw = self.get_parameter('rc_per_radps').value

        def stick(value):
            return int(max(-100, min(100, round(value))))

        # ROS: x forward, y left, z up, yaw CCW.  Tello rc: a right, b forward, c up, d yaw CW.
        # The signs of a and d are assumptions until the step 2 flight check confirms them.
        self.link.send_rc(stick(-k * msg.linear.y), stick(k * msg.linear.x),
                          stick(k * msg.linear.z), stick(-k_yaw * msg.angular.z))
        self.last_vel_time = time.time()

        

    def rc_watchdog(self):
        # rc cmds are sticky so this stops the drone's movement when rc cmds stops
        if self.last_vel_time is not None and time.time() - self.last_vel_time > 0.1:
            self.link.send_rc(0, 0, 0, 0)
            self.last_vel_time = None
            self.get_logger().info(f'no cmd_vel for {0.1} s: sent rc 0 0 0 0')


    def battery_check(self):
        # this works as battery check as well as keepalive signal to drone
        if not self.sdk_up:
            return
        battery = self.link.send('battery?', timeout=1.0)
        self.get_logger().info(f'keepalive: battery? -> {battery}')
        # if not self.link.drone_ready:
        #     self.low_count = self.low_count + 1 if int(battery) < 20 else 0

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
        node.destroy_node()
        rclpy.try_shutdown() 