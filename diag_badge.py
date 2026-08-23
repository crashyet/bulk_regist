import glob
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

for f in sorted(glob.glob('debug_captcha/crops/bg_crop_*.png')):
    im = cv2.imread(f)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    print(f'--- {f} ({w}x{h}) ---')
    print(f'  gray: min={gray.min()} max={gray.max()} mean={gray.mean():.0f}')
    # persentase piksel terang pada beberapa threshold
    for t in [170, 190, 210, 230]:
        pct = (gray > t).mean() * 100
        print(f'  >{t}: {pct:.0f}% piksel')
    raw = (gray > 170).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    print(f'  komponen putih (>170): {n-1}')
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touch = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        print(f'    comp{i}: bbox=({x},{y},{bw}x{bh}) area={area} touch_border={touch}')
