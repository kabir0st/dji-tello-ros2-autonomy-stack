import cv2

SQUARES = (11, 7)
MARKER_RATIO = 0.7
DICT = cv2.aruco.DICT_4X4_50
# Side of one square in metres, measured on the screen with a ruler:
# 8 squares across / 8, and 7 squares down / 7 (both should agree).
SQUARE_M = None


def make_board(square_m=1.0):
    # for drawing only the ratio matters, the real size is needed for calibration
    dictionary = cv2.aruco.getPredefinedDictionary(DICT)
    return cv2.aruco.CharucoBoard(SQUARES, square_m, MARKER_RATIO * square_m, dictionary)
