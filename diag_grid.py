import glob
import os
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

from geetest_cv_solver.vision import extract_badge_drawing, extract_prompt_drawing

# Prompt masks (baris 1)
qmasks = []
for f in sorted(glob.glob('debug_captcha/q*_clean.png')):
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    m = extract_prompt_drawing(im)
    qmasks.append(m)
row_q = np.hstack(qmasks[:4])

# Badge crops + masks (baris 2-3)
bmasks = []
crops_disp = []
for f in sorted(glob.glob('debug_captcha/crops/bg_crop_*.png')):
    im = cv2.imread(f)
    crops_disp.append(cv2.resize(im, (64, 64)))
    bmasks.append(extract_badge_drawing(im))
row_crop = np.hstack(crops_disp[:4])
row_b = np.hstack([cv2.cvtColor(m, cv2.COLOR_GRAY2BGR) for m in bmasks[:4]])

grid = np.vstack([
    cv2.cvtColor(row_q, cv2.COLOR_GRAY2BGR),
    row_crop,
    row_b,
])
cv2.imwrite('debug_captcha/diag_masks_grid.png', grid)
print('Grid disimpan: debug_captcha/diag_masks_grid.png')
print('Baris 1: prompt masks | Baris 2: badge crops | Baris 3: badge masks (pipeline baru)')