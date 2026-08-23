import glob
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

for f in sorted(glob.glob('debug_captcha/crops/bg_crop_*.png')):
    im = cv2.imread(f)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    H, W = s.shape
    yy, xx = np.mgrid[0:H, 0:W]
    disc = ((xx - W // 2) ** 2 + (yy - H // 2) ** 2) <= (min(W, H) // 2 - 2) ** 2

    sd, vd = s[disc], v[disc]
    print(f'--- {f} ---')
    print(f'  dalam disc: S median={np.median(sd):.0f} | V median={np.median(vd):.0f}')
    # Kandidat glyph putih: saturasi rendah + value tinggi
    white_glyph = (sd < 60) & (vd > 150)
    print(f'  putih (S<60,V>150): {white_glyph.mean()*100:.0f}% area disc')
    # Kandidat glyph gelap
    dark_glyph = vd < np.median(vd) * 0.6
    print(f'  gelap (V<med*0.6): {dark_glyph.mean()*100:.0f}% area disc')
