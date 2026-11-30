import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image

from board import make_board

OUT = Path(__file__).parent / 'calib_images'
MIN_CORNERS = 20
STILL_PX = 1.0
GAP_S = 2.0

class Capture(Node):

    def __init__(self):
        super().__init__('calib_capture')
        OUT.mkdir(exist_ok=True)
        self.detector = cv2.aruco.CharucoDetector(make_board())
        self.prev_ids = None
        self.prev_corners = None
        self.last_save = 0.0
        self.create_subscription(Image, '/drone/front', self.on_image, 1)
        print(f'saving to {OUT}')

    def on_image(self, msg):
        if (msg.width, msg.height) != (960, 720):   # only the real Tello stream
            return
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = self.detector.detectBoard(gray)

        # still = same corners as the last frame, and none of them moved
        still = (ids is not None and self.prev_ids is not None
                 and np.array_equal(ids, self.prev_ids)
                 and np.abs(corners - self.prev_corners).max() < STILL_PX)
        self.prev_ids, self.prev_corners = ids, corners

        if not still or len(ids) < MIN_CORNERS or time.time() - self.last_save < GAP_S:
            return

        path = OUT / f'{int(time.time())}.png'
        cv2.imwrite(str(path), img)
        self.last_save = time.time()
        print(f'\asaved {path.name}  corners {len(ids)}  total {len(list(OUT.glob("*.png")))}')


def main():
    rclpy.init()
    node = Capture()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
