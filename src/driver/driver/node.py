from driver.helper import parse_state
import rclpy
from rclpy.executors import MultiThreadedExecutor

from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from interfaces.msg import State 
from std_srvs.srv import Trigger
from driver.link import TelloLink

class Driver(Node):

    def __init__(self):
        super().__init__('driver')
        self.battery = None
        self.sdk_up = False
        self.height = 0.0
        self.low_count = 0
        self.create_timer(1.0, self.battery_check)
        self.link = TelloLink(on_state=self.on_state, on_reply=self.on_reply)
        self.pub_state = self.create_publisher(State, '/drone/state', 10)
        self.create_service(Trigger, '/drone/start', self.on_start)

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
        response.message = reply or f'no reply from Tello at {self.link.addr[0]} (on its Wi-Fi?)'
        self.get_logger().info(f'start: {response.message}')
        return response

    def battery_check(self):
        if self.sdk_up:
            reply = self.link.send('battery?', timeout=1.0)
            self.get_logger().info(f'keepalive: battery? -> {reply}')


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