import math
import threading
import time
import cv2
from geometry_msgs.msg import Twist, PointStamped
from interfaces.msg import State
from interfaces.srv import Command
from rclpy.time import Time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

from navigation.aruco_detect import MarkerDetector
SHOW_FRAME = True
LOST_S = 0.5


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

def rotate(xy, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])

def camera_to_body(t):
    """Camera (x right, y down, z forward) -> drone body (x forward, y left, z up)."""
    return np.array([t[2], -t[0], -t[1]])

class Mission(Node):
    def __init__(self):
        super().__init__("Mission")
        self.aruco_detector = MarkerDetector()
        # rad, CCW is + 
        self.yaw = None
        # yaw at take off
        self.yaw0 = 0.0
        self.image = np.zeros((720, 960, 3), np.uint8)

        self.marker_time = 0.0
        self.marker = None
        # xy in map frame
        self.map = {}
        self.running = False

        # subs
        self.create_subscription(State, '/drone/state', self.on_state, 10)
        self.create_subscription(Image, '/drone/front', self.on_image, 1)
        # pubs
        self.marker_pub = self.create_publisher(PointStamped, '/mission/marker', 10)
        if SHOW_FRAME:
            self.mission_view_pub = self.create_publisher(Image, '/mission/view', 1)

        self.create_service(Trigger, '/mission/start', self.on_start)
        self.create_service(Trigger, '/mission/stop', self.on_stop)
        self.get_logger().info('ready: press m in the dashboard to start the mission')

    def on_state(self, msg):
        self.yaw = msg.yaw

    def on_image(self, msg):
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
            found = self.aruco_detector.find(img)
            t, box = found if found is not None else (None, None)
            if t is not None:
                self.marker, self.marker_time = t, time.time()
                p = PointStamped(header=msg.header)
                p.point.x, p.point.y, p.point.z = map(float, t)
                self.marker_pub.publish(p)
            if SHOW_FRAME and self.mission_view_pub:
                img = img.copy()
                if t is not None:
                    d = self.aruco_detector
                    cv2.polylines(img, [box.astype(np.int32)], True, (0, 255, 0), 2)
                    px, _ = cv2.projectPoints(t.reshape(1, 3), np.zeros(3), np.zeros(3), d.K, d.dist)
                    u, v = px.ravel().astype(int)
                    cv2.circle(img, (u, v), 6, (0, 0, 255), -1)
                    cv2.putText(img, f'{t[2]:.2f} m', (u + 10, v), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                self.send_mission_frame(img)


    def send_mission_frame(self, img):
        if self.mission_view_pub.get_subscription_count() == 0:
            return
        msg = Image()
        msg.header.frame_id = 'front'
        msg.height, msg.width = img.shape[:2]
        msg.encoding = 'bgr8'
        msg.step = msg.width * 3
        msg.data.frombytes(img)
        self.mission_view_pub.publish(msg)


    def on_start(self, request, response):
        if self.running:
            response.message = "Mission already running"
        elif self.yaw is None:
            response.message = "No drone state yet."
        else:
            self.running, self.stop_requested = True, False
            threading.Thread(
                target=self.mission_loop, daemon=True
            ).start()
            response.success, response.message = True, 'Mission started'
        return response

    def on_stop(self, request, response):
        self.stop_requested = True
        response.success, response.message = True, 'Mission stopping, drone hover.'
        return response

    def mission_loop(self):
        self.get_logger().info('mission started')
        self.get_logger().info('mission done')
        self.running = False

    def fresh_marker(self):
        return self.marker if time.time() - self.marker_time < LOST_S else None

    



def main():
    rclpy.init()
    node = Mission()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.running = False
        rclpy.try_shutdown()