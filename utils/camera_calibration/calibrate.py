from pathlib import Path

import cv2
import numpy as np
import yaml

from board import SQUARE_M, make_board

HERE = Path(__file__).parent
IMAGES = HERE / 'calib_images'
OUT = HERE.parents[1] / 'src/navigation/config/tello_front_960x720.yaml'

if SQUARE_M is None:
    raise SystemExit('cannot find sqaure m')

board = make_board(SQUARE_M)
detector = cv2.aruco.CharucoDetector(board)

names, obj_points, img_points = [], [], []
for path in sorted(IMAGES.glob('*.png')):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None:
        continue
    obj, img = board.matchImagePoints(corners, ids)   # 3D board point <-> pixel, per corner
    names.append(path.name)
    obj_points.append(obj)
    img_points.append(img)

rms, K, dist, _, _, _, _, errors = cv2.calibrateCameraExtended(
    obj_points, img_points, (960, 720), None, None, flags=cv2.CALIB_FIX_K3)

print('error per image (px), worst first:')
for i in np.argsort(errors.ravel())[::-1]:
    print(f'  {errors[i, 0]:.3f}  {names[i]}')

np.set_printoptions(precision=4, suppress=True)
print(f'\nimages: {len(names)}')
print(f'RMS:    {rms:.3f} px')
print(f'K:\n{K}')
print(f'dist (k1 k2 p1 p2 k3): {dist.ravel()}')

data = {
    'image_width': 960,
    'image_height': 720,
    'camera_name': 'tello_front',
    'camera_matrix': {'rows': 3, 'cols': 3, 'data': K.ravel().tolist()},
    'distortion_model': 'plumb_bob',
    'distortion_coefficients': {'rows': 1, 'cols': 5, 'data': dist.ravel().tolist()},
    'rectification_matrix': {'rows': 3, 'cols': 3, 'data': np.eye(3).ravel().tolist()},
    'projection_matrix': {'rows': 3, 'cols': 4,
                          'data': np.hstack([K, np.zeros((3, 1))]).ravel().tolist()},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))
print(f'\nwrote {OUT}')
