import sys
from pathlib import Path

import cv2
import numpy as np
from depth_anything_3.api import DepthAnything3

# pixel 7a
FOCAL_PX = 2817.82
CALIB_LONG_SIDE_PX = 4032
MARKER_SIZE_M = 0.18
DICT = cv2.aruco.DICT_4X4_50
GREEN = (0, 255, 0)

path = "aruco.webp"
bgr = cv2.imread(str(path))
if bgr is None:
    sys.exit(f'cannot read {path}')
h, w = bgr.shape[:2]
focal = FOCAL_PX * max(w, h) / CALIB_LONG_SIDE_PX
K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])

params = cv2.aruco.DetectorParameters()
params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)
corners, ids, _ = detector.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
if ids is None:
    sys.exit(f'no ArUco marker found in {path}')

model = DepthAnything3.from_pretrained('depth-anything/DA3METRIC-LARGE')
raw = model.inference([cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)]).depth[0]
# meters = output * focal / 300, with focal in pixels of the image the model saw (
# resized to ~504 px)
print("raw depth : ", raw)
depth = raw * (focal * raw.shape[1] / w) / 300
depth = cv2.resize(depth, (w, h))

colored = ((depth - depth.min()) / (depth.max() - depth.min()) * 255).astype(np.uint8)
colored = cv2.applyColorMap(colored, cv2.COLORMAP_INFERNO)
marked = bgr.copy()

s = MARKER_SIZE_M / 2
square = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)  # TL, TR, BR, BL
font = w / 1000
for i, (box, marker_id) in enumerate(zip(corners, ids.ravel())):
    box = box.reshape(4, 2)
    _, _, tvec = cv2.solvePnP(square, box, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    aruco_m = tvec[2, 0]

    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [box.astype(np.int32)], 1)
    da3_m = float(np.median(depth[mask == 1]))

    text = f'id {marker_id}: aruco {aruco_m:.2f} m | DA3 {da3_m:.2f} m'
    print(f'{text} | diff {(da3_m - aruco_m) / aruco_m:+.0%}')
    for img in (marked, colored):
        cv2.polylines(img, [box.astype(np.int32)], True, GREEN, max(2, int(3 * font)))
        cv2.putText(img, text, (20, int((i + 1) * 45 * font)), cv2.FONT_HERSHEY_SIMPLEX, font, GREEN,
                    max(1, int(2 * font)))

for name, img in (('depth', colored), ('aruco', marked)):
    cv2.imwrite(str(f'output_{name}.png'), img)
