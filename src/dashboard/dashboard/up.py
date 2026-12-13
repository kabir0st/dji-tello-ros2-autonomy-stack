from functools import partial
import signal

import cv2
from interfaces.msg import State
from interfaces.srv import Command
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

HELP = ('keys: Enter: start | t: takeoff | l: land | Space: stop | Backspace: EMERGENCY\n'
        '      g: grid mode | s: search mode | n: stop the mode (land) | q: quit\n'
        '      l, Space and Backspace also stop the mode')
COMMANDS = {ord('t'): 'takeoff', ord('l'): 'land', ord(' '): 'stop', 8: 'emergency'}
TRIGGERS = {13: '/drone/start', ord('g'): '/mission/grid', ord('s'): '/mission/search',
            ord('n'): '/mission/stop'}
# all in one window, three next to each other
PICTURES = {'tello': '/drone/front', 'perception': '/perception/debug',
            'topdown': '/mission/topdown', 'command': '/mission/command',
            'objects': '/perception/objects', 'depth': '/perception/depth'}
COLUMNS, ROWS = 3, 2
WIDTH, HEIGHT = 640, 480      # px of one picture in the window


class MissionControl(Node):

    def __init__(self):
        super().__init__('mission_control')
        self.state = None
        self.window = np.zeros((ROWS * HEIGHT, COLUMNS * WIDTH, 3), np.uint8)
        self.create_subscription(State, '/drone/state', self.on_state, 10)
        for place, (name, topic) in enumerate(PICTURES.items()):
            self.show(place, name)
            self.create_subscription(Image, topic, partial(self.on_image, place, name), 1)
        self.command = self.create_client(Command, '/drone/command')
        self.triggers = {key: self.create_client(Trigger, name) for key, name in TRIGGERS.items()}
        self.create_timer(0.2, self.print_state)

    def on_state(self, msg):
        self.state = msg

    def on_image(self, place, name, msg):
        self.show(place, name,
                  np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3))

    def show(self, place, name, picture=None):
        """Put a picture in its place in the window. Without one the place stays blank."""
        row, column = divmod(place, COLUMNS)
        cell = self.window[row * HEIGHT:(row + 1) * HEIGHT, column * WIDTH:(column + 1) * WIDTH]
        if picture is not None:
            scale = min(WIDTH / picture.shape[1], HEIGHT / picture.shape[0])
            picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            height, width = picture.shape[:2]
            top, left = (HEIGHT - height) // 2, (WIDTH - width) // 2
            cell[:] = 0
            cell[top:top + height, left:left + width] = picture
        cv2.putText(cell, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.rectangle(cell, (0, 0), (WIDTH - 1, HEIGHT - 1), (90, 90, 90), 1)

    def on_key(self, key):
        if key in COMMANDS:
            self.command.call_async(Command.Request(command=COMMANDS[key]))
            if key != ord('t'):      # or the running mode would fly on
                self.triggers[ord('n')].call_async(Trigger.Request())
        elif key in self.triggers:
            self.triggers[key].call_async(Trigger.Request())

    def print_state(self):
        if self.state is None:
            text = 'no state yet: click the dashboard window and press Enter'
        else:
            fields = [f for f in State.get_fields_and_field_types() if f != 'header']
            text = '\n'.join(f'{f:12} {round(getattr(self.state, f), 2)}' for f in fields)
        print('\033[2J\033[H' + text + '\n\n' + HELP, flush=True)   # clear screen, print


def main():
    rclpy.init()
    node = MissionControl()
    key = 0
    cv2.namedWindow('dashboard', cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)     # can be resized
    cv2.resizeWindow('dashboard', 1440, 720)
    try:
        while rclpy.ok() and key != ord('q'):
            rclpy.spin_once(node, timeout_sec=0.01)
            cv2.imshow('dashboard', node.window)
            key = cv2.waitKey(1) & 0xFF
            node.on_key(key)
    except KeyboardInterrupt:
         # ros2 run passes Ctrl-C on twice
        signal.signal(signal.SIGINT, signal.SIG_IGN)  
    node.destroy_node()
    rclpy.try_shutdown()
