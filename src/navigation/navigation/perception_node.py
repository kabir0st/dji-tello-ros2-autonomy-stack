"""
publishes poles found on /perception/landmarks, 
stamped with the frame's capture time and the frame
with the legs drawn on /perception/debug. 
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from interfaces.msg import Landmark, LandmarkArray, State
from navigation.camera import Camera
from navigation.poles import draw, PoleDetector
from navigation.site import Site
from navigation.utils import CAMERA_TILT
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image


class Perception(Node):

    def __init__(self):
        super().__init__('perception')
        config = Path(get_package_share_directory('navigation')) / 'config'
        site = Site(config / 'site.yaml')
        camera = Camera(config / 'tello_front_960x720.yaml', CAMERA_TILT)
        self.poles = PoleDetector(camera, site)
        self.names = site.leg_names
        # rad, + = nose down
        self.pitch = 0.0

        self.create_subscription(State, '/drone/state', self.on_state, 10)
        self.create_subscription(Image, '/drone/front', self.on_front, 1)
        self.landmarks_pub = self.create_publisher(LandmarkArray, '/perception/landmarks', 10)
        self.debug_pub = self.create_publisher(Image, '/perception/debug', 1)
        self.get_logger().info(f'perception ready: legs {self.names}')

    def on_state(self, msg):
        self.pitch = msg.pitch

    def on_front(self, msg):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        poles = self.poles.find(img, self.pitch)

        out = LandmarkArray(header=msg.header)
        out.landmarks = [Landmark(kind=Landmark.POLE, id=self.names.index(name),
                                  bearing=float(pole.bearing), range=float(pole.distance))
                         for name, pole in poles.items()]
        self.landmarks_pub.publish(out)

        if self.debug_pub.get_subscription_count() > 0:
            shown = draw(img.copy(), poles, self.poles.rejected)
            debug = Image(header=msg.header, height=msg.height, width=msg.width,
                          encoding='bgr8', step=msg.step)
            debug.data.frombytes(shown.tobytes())
            self.debug_pub.publish(debug)


def main():
    rclpy.init()
    try:
        rclpy.spin(Perception())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    rclpy.try_shutdown()
