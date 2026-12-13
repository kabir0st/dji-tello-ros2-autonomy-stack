"""
The flight recorder: writes everything the nodes say to one folder per launch.

logs/<date_time>/ in the folder the launch was started from:
  data.jsonl          one line per message: t (time it came in, s), topic, and what was in it
  front/ topdown/ objects/      the pictures, each with a line in data.jsonl that names the file
  site.yaml utils.py  the settings it flew with
"""
from functools import partial
import json
from pathlib import Path
import shutil
import time

from ament_index_python.packages import get_package_share_directory
import cv2
from geometry_msgs.msg import PoseStamped, Twist
from interfaces.msg import LandmarkArray, State
from navigation import utils
import numpy as np
from rcl_interfaces.msg import Log
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosidl_runtime_py.convert import message_to_ordereddict
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32, String

MESSAGES = {
    '/drone/state': State, '/tello/cmd_vel': Twist, '/navigation/pose': PoseStamped,
    '/perception/landmarks': LandmarkArray, '/perception/things': LaserScan,
    '/perception/pots': LandmarkArray, '/perception/height': Float32,
    '/mission/log': String,      # what the mission knows and wants, as JSON
    '/rosout': Log,              # the text of every node: also each command and rc the driver sent
}
PICTURES = {'/drone/front': 0.2, '/mission/topdown': 1.0, '/perception/objects': 1.0,
            '/perception/depth': 1.0}     # s apart


class Recorder(Node):

    def __init__(self):
        super().__init__('recorder')
        self.folder = Path('logs', time.strftime('%Y-%m-%d_%H-%M-%S')).resolve()
        self.folder.mkdir(parents=True)
        site = Path(get_package_share_directory('navigation')) / 'config/site.yaml'
        for settings in (site, utils.__file__):
            shutil.copy(settings, self.folder)
        self.data = open(self.folder / 'data.jsonl', 'w', buffering=1)     # safe after each line
        self.last = dict.fromkeys(PICTURES, 0.0)      # time of the last picture written
        for topic, kind in MESSAGES.items():
            self.create_subscription(kind, topic, partial(self.on_message, topic), 50)
        for topic in PICTURES:
            (self.folder / topic.split('/')[-1]).mkdir()
            self.create_subscription(Image, topic, partial(self.on_picture, topic), 1)
        self.get_logger().info(f'recording to {self.folder}')

    def write(self, topic, message):
        line = {'t': round(time.time(), 3), 'topic': topic, **message}
        # 0.3499999940395355 is the float32 0.35: four decimals are plenty
        line = json.loads(json.dumps(line), parse_float=lambda text: round(float(text), 4))
        self.data.write(json.dumps(line) + '\n')

    def on_message(self, topic, msg):
        self.write(topic, json.loads(msg.data) if topic == '/mission/log'
                   else message_to_ordereddict(msg))

    def on_picture(self, topic, msg):
        now = time.time()
        if now - self.last[topic] < PICTURES[topic]:
            return
        self.last[topic] = now
        file = f'{topic.split("/")[-1]}/{now:.3f}.jpg'
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        cv2.imwrite(str(self.folder / file), img)
        self.write(topic, {'header': message_to_ordereddict(msg.header), 'file': file})


def main():
    rclpy.init()
    try:
        rclpy.spin(Recorder())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    rclpy.try_shutdown()
