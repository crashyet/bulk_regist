import glob
import sys

import cv2
import numpy as np

CHARS = ' .:-=+*#%@'

def ascii_gray(img, w=48):
    h = int(w * img.shape[0] / img.shape[1] / 2)
    small = cv2.resize(img, (w, max(6, h)), interpolation=cv2.INTER_AREA)
    return [''.join(CHARS[min(9, int(v) * 10 // 256)] for v in row) for row in small]

# Fokus ke badge 3 yang glyph-nya jelas di raw
f = 'debug_captcha/crops/bg_crop_3.png'
im = cv2.imread(f)
g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
h, w = g.shape
roi = np.zeros((h, w), dtype=np.uint8)
cv2.circle(roi, (w // 2, h // 2), int(min(w, h) / 2) - 2, 255, -1)
disc = g[roi > 0]
thresh, _ = cv2.threshold(disc, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
print(f'otsu={thresh:.0f}')
print('GELAP (< otsu):')
for line in ascii_gray(((g < thresh) * 255).astype(np.uint8)):
    print(line)
print()
print('TERANG (>= otsu):')
for line in ascii_gray(((g >= thresh) * 255).astype(np.uint8)):
    print(line)