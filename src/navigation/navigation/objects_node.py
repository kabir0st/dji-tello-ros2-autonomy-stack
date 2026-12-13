"""
The slow eyes: things in the way, the tabletop above and plant pots, a few times a second.

It is a process of its own, so that the models never hold up the leg tags or the flying.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import cv2
from geometry_msgs.msg import PoseStamped
from interfaces.msg import Landmark, LandmarkArray, State
from navigation import depth
from navigation.camera import Camera
from navigation.pots import PotDetector
from navigation.site import Site
from navigation.utils import CAMERA_TILT, GROUND
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Float32


class Objects(Node):

    def __init__(self):
        super().__init__('objects')
        share = Path(get_package_share_directory('navigation'))
        if not (share / 'models/depth.onnx').exists():
            raise SystemExit('objects: no models. Run utils/get_models.sh, then build navigation')
        camera = Camera(share / 'config/tello_front_960x720.yaml', CAMERA_TILT)
        self.site = Site(share / 'config/site.yaml')
        self.depth = depth.Depth(share / 'models/depth.onnx', camera)
        self.pots = PotDetector(share / 'models/pots.onnx', camera)
        self.pitch = 0.0         # rad, + = nose down
        self.height = None       # m above the floor, from the mission node

        self.create_subscription(State, '/drone/state', self.on_state, 10)
        self.create_subscription(PoseStamped, '/navigation/pose', self.on_pose, 10)
        self.create_subscription(Image, '/drone/front', self.on_front, 1)
        self.things_pub = self.create_publisher(LaserScan, '/perception/things', 1)
        self.height_pub = self.create_publisher(Float32, '/perception/height', 1)
        self.pots_pub = self.create_publisher(LandmarkArray, '/perception/pots', 1)
        self.debug_pub = self.create_publisher(Image, '/perception/objects', 1)
        self.depth_pub = self.create_publisher(Image, '/perception/depth', 1)
        self.get_logger().info('objects ready: depth and pots')

    def on_state(self, msg):
        self.pitch = msg.pitch

    def on_pose(self, msg):
        self.height = msg.pose.position.z

    def on_front(self, msg):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        pitch, height = self.pitch, self.height      # as they were when the picture came in
        seen = self.depth.picture(img)
        if self.depth_pub.get_subscription_count() > 0:
            self.depth_pub.publish(to_image(coloured(seen), msg.header))
        if height is None or height < GROUND:
            return      # on the ground: there is no floor in view to measure with

        points = self.depth.points(seen, pitch, height)
        ranges = depth.things(points)
        self.things_pub.publish(LaserScan(
            header=msg.header, angle_min=depth.BEARINGS[0], angle_max=depth.BEARINGS[-1],
            angle_increment=depth.BEARINGS[1] - depth.BEARINGS[0], range_max=depth.SEE,
            ranges=ranges.tolist()))
        top = depth.height_from_top(points, height, self.site.lowest_part)
        if top is not None:
            self.height_pub.publish(Float32(data=float(top)))

        pots = self.pots.find(img, pitch, height)
        self.pots_pub.publish(LandmarkArray(header=msg.header, landmarks=[
            Landmark(kind=Landmark.PLANT, bearing=float(bearing), range=float(distance),
                     height=float(high)) for bearing, distance, high, _ in pots]))
        if self.debug_pub.get_subscription_count() > 0:
            self.debug_pub.publish(to_image(draw(points, ranges, pots, top), msg.header))


def to_image(img, header):
    msg = Image(header=header, height=img.shape[0], width=img.shape[1],
                encoding='bgr8', step=img.shape[1] * 3)
    msg.data.frombytes(img.tobytes())
    return msg


def coloured(seen):
    """Colour the model's depths as they come: red = close, blue = far, within each picture."""
    near = cv2.normalize(-seen, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img = cv2.applyColorMap(near, cv2.COLORMAP_JET)
    return cv2.resize(img, (960, 720), interpolation=cv2.INTER_NEAREST)


def draw(points, ranges, pots, top):
    """Draw the distances (red = close, blue = 3 m), what is in the way (white) and the pots."""
    far = np.clip(np.linalg.norm(points, axis=0) / 3, 0, 1)
    img = cv2.applyColorMap((255 * (1 - far)).astype(np.uint8), cv2.COLORMAP_JET)
    img[(np.abs(points[2]) < depth.BAND) & (np.hypot(*points[:2]) < depth.SEE)] = 255
    img = cv2.resize(img, (960, 720), interpolation=cv2.INTER_NEAREST)
    for _, distance, high, box in pots:
        left, top_px, right, bottom = box.astype(int).tolist()
        cv2.rectangle(img, (left, top_px), (right, bottom), (0, 255, 0), 3)
        cv2.putText(img, f'pot {distance:.2f} m, {high:.2f} m tall', (left, max(25, top_px - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    text = f'in the way: {ranges.min():.2f} m' if np.isfinite(ranges.min()) else 'way is free'
    text += '' if top is None else f' | height from the tabletop: {top:.2f} m'
    cv2.putText(img, text, (10, 705), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def main():
    rclpy.init()
    try:
        rclpy.spin(Objects())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    rclpy.try_shutdown()
