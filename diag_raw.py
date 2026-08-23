import glob
import sys

import cv2
import numpy as np

CHARS = ' .:-=+*#%@'

def ascii_gray(img, w=48):
    h = int(w * img.shape[0] / img.shape[1] / 2)
    small = cv2.resize(img, (w, max(6, h)), interpolation=cv2.INTER_AREA)
    lines = []
    for row in small:
        line = ''.join(CHARS[min(9, int(v) * 10 // 256)] for v in row)
        lines.append(line)
    return lines

print('===== RAW CROPS (bg_crop_*) =====')
for f in sorted(glob.glob('debug_captcha/crops/bg_crop_*.png')):
    im = cv2.imread(f)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    print(f'--- {f} ---')
    for line in ascii_gray(g):
        print(line)

print()
print('===== CLEAN BADGES (b*_clean.png) =====')
for f in sorted(glob.glob('debug_captcha/b*_clean.png')):
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if im is None:
        continue
    g = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY) if len(im.shape) == 3 else im
    print(f'--- {f} shape={im.shape} ---')
    for line in ascii_gray(g):
        print(line)