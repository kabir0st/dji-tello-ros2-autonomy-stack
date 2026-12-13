from dataclasses import dataclass
import math

import cv2
from navigation.utils import camera_to_body
import numpy as np

DICT = cv2.aruco.DICT_4X4_50
TAG_OUT = 0.025     # m from the middle of a leg to the tag on its side


@dataclass
class Pole:
    # rad, left positive
    bearing: float 
    # m, horizontal, from the camera to the middle of the leg
    distance: float       
    # 4 x 2 px, for draw()
    outline: np.ndarray   


class PoleDetector:

    def __init__(self, camera, site):
        self.camera = camera    # navigation.camera.Camera
        self.names = dict(zip(site.leg_tags, site.leg_names))   # tag id -> leg name
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)
        h = site.tag_size / 2
        # tag corners in the tag's own frame, in the detector's order: TL, TR, BR, BL
        self.square = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
        self.rejected = ()      # squares in the last frame that did not read as a tag

    def find(self, bgr, pitch):
        """Return {leg name: Pole} for the legs in the frame. pitch in rad, + = nose down."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        quads, ids, self.rejected = self.detector.detectMarkers(gray)
        poles = {}
        for quad, tag in zip(quads, [] if ids is None else ids.ravel()):
            if tag in self.names:
                # where the tag is from the camera, from its known size
                _, turn, t = cv2.solvePnP(self.square, quad, self.camera.K, self.camera.dist,
                                       flags=cv2.SOLVEPNP_IPPE_SQUARE)
                # the middle of the leg is straight behind the tag, whichever side it is on
                middle = t.ravel() - TAG_OUT * cv2.Rodrigues(turn)[0][:, 2]
                forward, left, _ = camera_to_body(middle, self.camera.tilt + pitch)
                poles[self.names[tag]] = Pole(math.atan2(left, forward),
                                              math.hypot(forward, left), quad.reshape(4, 2))
        return poles


def draw(img, poles, rejected=()):
    """
    Draw every leg found with its name, range and bearing.

    Squares that did not read are drawn in red. A red square round a tag: its outline was found
    but not its pattern (blur, too far, glare). No square round a tag: the outline was not found
    (print too faint, no white edge, tag bent).
    """
    for quad in rejected:
        cv2.polylines(img, [quad.astype(np.int32)], True, (0, 0, 255), 1)
    for name, pole in poles.items():
        cv2.polylines(img, [pole.outline.astype(np.int32)], True, (0, 255, 0), 2)
        u, v = pole.outline.min(axis=0).astype(int)
        text = f'{name} {pole.distance:.2f} m {math.degrees(pole.bearing):+.0f} deg'
        cv2.putText(img, text, (max(0, u - 60), max(20, v - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
    cv2.putText(img, f'legs: {len(poles)} (red: a square that did not read)', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img
