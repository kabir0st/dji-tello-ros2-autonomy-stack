# Nano Drone for Plant Health Monitoring Under Solar Panels

> **Active project:** some parts are still being built.

This project is building a small autonomous drone that flies under solar panels and checks the health of the plants growing there. Growing crops and producing solar power on the same land is called agrivoltaics. The panels hide the plants from drones flying above, but a nano drone is small enough to fly underneath.

![A large drone sees only the panels from above, while a nano drone flies under them and sees the plants](docs/concept.png)

It is a team project in the course Design of Embedded and Intelligent Systems at Halmstad University, by Kabir Tamari and Binay Kumar Sah with bachelor students Safaa Hameesh, Hayat Aodi and Dima Abujalila. This repository contains the drone's flight software.


The design is a modified DJI Tello controlled through ROS 2:

- **Path:** the panel layout is known in advance, so the drone plans a grid that covers the area under one panel.
- **Flight:** pure pursuit follows the path, and proportional (P) control keeps the drone aligned with markers.
- **Vision:** depth estimation detects obstacles, and segmentation finds the panel legs so the drone can correct its position.
- **Plant sensing:** two downward-facing ESP32 cameras, one RGB and one near-infrared (NIR), take pictures at the same moment.
- **Plant health:** the pictures are stitched into a map. Healthy leaves absorb red light and reflect NIR, and NDVI turns this into a health score: `(NIR − Red) / (NIR + Red)`.

| Flying under a table with a solar panel on top | Following a marker at a set distance |
|---|---|
| ![Tello flying under a table that holds a solar panel](docs/under_panel.webp) | ![Drone camera view with a detected marker](docs/marker_follow.webp) |

## Run it

Requires ROS 2 Lyrical. From the repository folder:

```bash
source /opt/ros/lyrical/setup.bash
sudo apt install python3-colcon-common-extensions python3-rosdep python3-av
sudo rosdep init   # first time only
rosdep update
rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install
```

Connect to the Tello's Wi-Fi, then use two terminals:

```bash
# Terminal 1: driver, navigation and gamepad
source install/setup.bash
ros2 launch stack all.xml

# Terminal 2: dashboard
source install/setup.bash
ros2 run dashboard up
```

Click the dashboard window and press `Enter` to connect. The terminal lists the other keys.


```
sudo apt install python3-onnxruntime python3-av
utils/get_models.sh
source /opt/ros/lyrical/setup.zsh && colcon build --symlink-install```
