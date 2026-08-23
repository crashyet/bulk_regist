import glob
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

from geetest_cv_solver.vision import extract_badge_drawing, extract_prompt_drawing


def ascii_art(mask, w=32):
    h = int(w * mask.shape[0] / mask.shape[1] / 2)  # /2 karena karakter tinggi
    small = cv2.resize(mask, (w, max(4, h)), interpolation=cv2.INTER_AREA)
    lines = []
    for row in small:
        line = ''.join('#' if v > 127 else '.' for v in row)
        lines.append(line)
    return lines

print('========== PROMPT ICONS ==========')
for f in sorted(glob.glob('debug_captcha/q*_clean.png')):
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    m = extract_prompt_drawing(im)
    print(f'--- {f} ---')
    for line in ascii_art(m):
        print(line)

print()
print('========== BADGE GLYPHS ==========')
for f in sorted(glob.glob('debug_captcha/crops/bg_crop_*.png')):
    im = cv2.imread(f)
    m = extract_badge_drawing(im)
    print(f'--- {f} ---')
    for line in ascii_art(m):
        print(line)