std_msgs/Header header
float32 roll          # rad, + = right side down
float32 pitch         # rad, + = nose down
float32 yaw           # rad, CCW-positive
float32 vgx           # m/s, forward +. In 0.1 m/s steps: slower than that reads as 0
float32 vgy           # m/s, left +. Both maybe along the nose at power-on, not the nose now
float32 vgz           # m/s, up +
float32 agx           # m/s^2, body frame forward-left-up; reads +9.8 on z at rest
float32 agy           # m/s^2 (y sign follows from the axis flip; check with a roll test)
float32 agz           # m/s^2
float32 tof           # m, distance to the floor
float32 height        # m, Tello 'h' (relative to takeoff)
float32 baro          # m, relative; about 0.13 m noise at rest
int32 battery         # percent
float32 temp_low      # degC
float32 temp_high     # degC
int32 flight_time     # s, motor-on time
