import math
from collections import defaultdict

DEG = math.pi / 180
DM = 0.1

def fix_values(raw):
    r = defaultdict(float, raw)
    return {
        'roll': DEG * r['roll'],
        'pitch': -DEG * r['pitch'],
        'yaw': -DEG * r['yaw'],
        'vgx': -DM * r['vgx'],
        'vgy': -DM * r['vgy'],
        'vgz': DM * r['vgz'],
        'agx': r['agx'],
        'agy': r['agy'],
        'agz': r['agz'],
        'tof': r['tof'],
        'height': r['h'],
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

