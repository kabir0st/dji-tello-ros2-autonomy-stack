std_msgs/Header header
float32 roll          # rad, + = right side down
float32 pitch         # rad, + = nose down
float32 yaw           # rad, CCW-positive (Tello reports clockwise-positive degrees)
float32 vgx           # m/s, Tello dm/s x0.1 (0.1 m/s resolution); sign/frame: see references.md
float32 vgy
float32 vgz
float32 agx           # m/s^2
float32 agy
float32 agz
float32 tof           # m, ToF range to the floor along body -z; NaN if out of range
float32 height        # m, Tello 'h' (relative to takeoff)
float32 baro          # m
int32 battery         # percent
float32 temp_low      # degC
float32 temp_high     # degC
int32 flight_time     # s, motor-on time
