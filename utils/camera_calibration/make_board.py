import cv2
import numpy as np

from board import SQUARES, make_board

SCREEN_W, SCREEN_H = 2880, 1800 
cols, rows = SQUARES
# whole pixels per square so the edges stay sharp, half a square of white border around
square_px = min(SCREEN_W // (cols + 1), SCREEN_H // (rows + 1))
board = make_board().generateImage((cols * square_px, rows * square_px))

screen = np.full((SCREEN_H, SCREEN_W), 255, np.uint8)
y = (SCREEN_H - board.shape[0]) // 2
x = (SCREEN_W - board.shape[1]) // 2
screen[y:y + board.shape[0], x:x + board.shape[1]] = board

print(f'square = {square_px} px')
cv2.namedWindow('board', cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
cv2.setWindowProperty('board', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.imshow('board', screen)
cv2.waitKey(0)
