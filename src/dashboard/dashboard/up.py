import signal

import cv2
from interfaces.msg import State
from interfaces.srv import Command
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

HELP = 'keys: Enter: start | m: mission start | n: mission stop | t: takeoff | l: land | Space: stop | Backspace: EMERGENCY | q: quit'
COMMANDS = {ord('t'): 'takeoff', ord('l'): 'land', ord(' '): 'stop', 8: 'emergency'}


class MissionControl(Node):

    def __init__(self):
        super().__init__('mission_control')
        self.state = None
        self.image = np.zeros((720, 960, 3), np.uint8)
        self.create_subscription(State, '/drone/state', self.on_state, 10)
        self.create_subscription(Image, '/drone/front', self.on_image, 1)
        self.start = self.create_client(Trigger, '/drone/start')
        self.command = self.create_client(Command, '/drone/command')
        self.mission_start = self.create_client(Trigger, '/mission/start')
        self.mission_stop = self.create_client(Trigger, '/mission/stop')
        self.create_timer(0.2, self.print_state)
        self.mission_view = None
        self.create_subscription(Image, '/mission/view', self.on_mission_view, 10)

    def on_state(self, msg):
        self.state = msg

    def on_image(self, msg):
        self.image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)

    def on_key(self, key):
        if key == 13:
            self.start.call_async(Trigger.Request())
        elif key in COMMANDS:
            self.command.call_async(Command.Request(command=COMMANDS[key]))
        elif key == ord('m'):
            self.mission_start.call_async(Trigger.Request())
        elif key == ord('n'):
            self.mission_stop.call_async(Trigger.Request())

    def print_state(self):
        if self.state is None:
            text = 'no state yet: click the video window and press Enter'
        else:
            fields = [f for f in State.get_fields_and_field_types() if f != 'header']
            text = '\n'.join(f'{f:12} {round(getattr(self.state, f), 2)}' for f in fields)
        print('\033[2J\033[H' + text + '\n\n' + HELP, flush=True)   # clear screen, print

    def on_mission_view(self, msg):
        self.mission_view = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)


def main():
    rclpy.init()
    node = MissionControl()
    key = 0
    try:
        while rclpy.ok() and key != ord('q'):
            rclpy.spin_once(node, timeout_sec=0.01)
            cv2.imshow('tello', node.image)
            if node.mission_view is not None:
                cv2.imshow('mission view', node.mission_view)
            key = cv2.waitKey(1) & 0xFF
            node.on_key(key)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   
    node.destroy_node()
    rclpy.try_shutdown()
