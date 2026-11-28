# DJI Tello ROS 2 Stack

## 1. Install

```bash
sudo apt install python3-colcon-common-extensions python3-rosdep ros-lyrical-foxglove-bridge
```

## 2. Get the code and build it

```bash
source /opt/ros/lyrical/setup.bash
sudo rosdep init
rosdep update
rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install
```

```bash
source install/setup.bash
ros2 launch stack all.xml
```

- Open **https://app.foxglove.dev** 
- Click **Open connection → Foxglove WebSocket → `ws://localhost:8765`**.

```bash
ros2 service call /drone/start std_srvs/srv/Trigger
```
