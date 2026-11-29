# DJI Tello ROS 2 Stack

## 1. Install

```bash
sudo apt install python3-colcon-common-extensions python3-rosdep
```

## 2. Get the code and build it

```bash
source /opt/ros/lyrical/setup.bash
sudo rosdep init
rosdep update
rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install
```

## 3. Fly

Connect to the Tello's Wi-Fi, then use two terminals:

```bash
# terminal 1: driver + gamepad
source install/setup.bash
ros2 launch stack all.xml

# terminal 2: status here, video in a window
source install/setup.bash
ros2 run dashboard mission_control
```

Gamepad: hold LB to fly, release and the drone hovers. Left stick climbs and turns, right
stick flies forward/back and sideways. RB is turbo.
