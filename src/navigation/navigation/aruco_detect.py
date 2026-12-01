from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import yaml

MARKER_SQUARE_SIZE = 18 * 0.01
MARKER_IDS = (41, 42, 43, 44, 45)
DICT = cv2.aruco.DICT_4X4_50
CALIB = 'tello_front_960x720.yaml'


class MarkerDetector:
    def __init__(self):
        self.K, self.dist = self.load_camera_config()
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # sub-pixel corners
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)
        h = MARKER_SQUARE_SIZE / 2
        # marker corners in the marker's own frame, in the detector's order: TL, TR, BR, BL
        self.corners = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)

    def load_camera_config(self):
        path = Path(get_package_share_directory('navigation')) / 'config' / CALIB
        cal = yaml.safe_load(path.read_text())
        K = np.array(cal['camera_matrix']['data']).reshape(3, 3)
        dist = np.array(cal['distortion_coefficients']['data'])
        return K, dist

    
    def find(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return None
        ours = [i for i in range(len(ids)) if ids[i][0] in MARKER_IDS]
        if not ours:
            return None
        i = max(ours, key=lambda i: cv2.contourArea(corners[i].reshape(4, 2)))  # = closest
        biggest, marker_id = corners[i], int(ids[i][0])
        ok, rvec, tvec = cv2.solvePnP(self.corners, biggest.reshape(4, 2), self.K, self.dist,
                                   flags=cv2.SOLVEPNP_IPPE_SQUARE)
        normal = cv2.Rodrigues(rvec)[0][:, 2]
        return (tvec.ravel(), biggest.reshape(4, 2), marker_id, normal) if ok else None
