import glob
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

from geetest_cv_solver.vision import extract_prompt_drawing, count_holes

for f in sorted(glob.glob('debug_captcha/q*_clean.png')):
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    print(f'--- {f} ---')
    print(f'  shape={im.shape}')
    if len(im.shape) == 3 and im.shape[2] == 4:
        a = im[:, :, 3]
        print(f'  alpha: min={a.min()} max={a.max()} mean={a.mean():.0f} | >50: {(a>50).mean()*100:.0f}%')
    g = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY) if len(im.shape) == 3 else im
    print(f'  gray: min={g.min()} max={g.max()} mean={g.mean():.0f} | <220: {(g<220).mean()*100:.0f}%')
    m = extract_prompt_drawing(im)
    print(f'  mask final: fill={np.mean(m>0):.2f} holes={count_holes(m)} piksel_putih={(m>0).sum()}')