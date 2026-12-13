import math
from collections import defaultdict

DEG = math.pi / 180
DM = 0.1
CM = 0.01
# Tello accelerations are milli-g: about -1000 on z at rest (its z axis points down)
MG = 9.80665 / 1000

def fix_values(raw):
    r = defaultdict(float, raw)
    return {
        'roll': DEG * r['roll'],
        'pitch': -DEG * r['pitch'],
        'yaw': -DEG * r['yaw'],
        # forward-right-down too: checked against the leg tags on the flight of 2026-12-13
        'vgx': DM * r['vgx'],
        'vgy': -DM * r['vgy'],
        'vgz': -DM * r['vgz'],
        # Tello body axes are forward-right-down; ROS is forward-left-up, so flip y and z
        'agx': MG * r['agx'],
        'agy': -MG * r['agy'],
        'agz': -MG * r['agz'],
        'tof': CM * r['tof'],
        'height': CM * r['h'],
        'baro': r['baro'],
        'battery': int(r['bat']),
        'temp_low': r['templ'],
        'temp_high': r['temph'],
        'flight_time': int(r['time']),
    }

def parse_state(text):
    out = {}
    for field in text.strip().split(';'):
        key, sep, value = field.partition(':')
        if not sep:
            continue
        try:
            out[key] = float(value)
        except ValueError:
            pass
    return fix_values(out)

