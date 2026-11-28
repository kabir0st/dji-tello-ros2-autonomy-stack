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
        self.get_logger().info(f"State : {text} : {stamp}", throttle_duration_sec=1)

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

    # several threads: the service can wait on a long 'go' while timers and other calls still run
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