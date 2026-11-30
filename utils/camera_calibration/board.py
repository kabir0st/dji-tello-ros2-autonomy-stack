import cv2

SQUARES = (11, 7)
MARKER_RATIO = 0.7
DICT = cv2.aruco.DICT_4X4_50
# whole board 265 mm across / 11 = 24.1 mm, 170 mm down / 7 = 24.3 mm
SQUARE_M = 0.0241


def make_board(square_m=1.0):
    dictionary = cv2.aruco.getPredefinedDictionary(DICT)
    return cv2.aruco.CharucoBoard(SQUARES, square_m, MARKER_RATIO * square_m, dictionary)
