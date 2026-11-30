
from interfaces.msg import State
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image


class Estimator(Node):
    def __init__(self):
        super().__init__('estimator')
        self.x = 0.0
        self.y = 0.0
        # z comes from height
        self.z = 0.0
        self.create_subscription(
            State, '/drone/state', self.on_state ,1
            )
        self.create_subscription(Image, '/drone/front', self.on_image, 1)

        self.estimate_pub = self.create_publisher(
            PoseStamped, '/estimator/pos', 1
        )


    def on_state(self, state:State):
        print(state)

    def on_image(self, frame):
        pass