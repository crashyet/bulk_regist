import glob
import sys

import cv2
import numpy as np

for f in sorted(glob.glob('debug_captcha/crops/bg_crop_*.png')):
    im = cv2.imread(f)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    roi = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(roi, (w // 2, h // 2), int(min(w, h) / 2) - 2, 255, -1)
    disc = gray[roi > 0]
    thresh, _ = cv2.threshold(disc, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    print(f'{f}: otsu_thresh={thresh:.0f}')
    print(f'  disc: min={disc.min()} max={disc.max()} mean={disc.mean():.0f}')
    hist = np.bincount(disc.flatten(), minlength=256)
    # print histogram ringkas (16 bin)
    bins = hist.reshape(16, 16).sum(axis=1)
    total = bins.sum()
    print('  hist16:', ' '.join(f'{b*100//total:>3}' for b in bins))
    dark_pct = ((disc < thresh).mean()) * 100
    print(f'  piksel < thresh: {dark_pct:.0f}%')