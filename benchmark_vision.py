import glob
import os

import cv2
import numpy as np

from geetest_cv_solver.vision import compute_similarity

files = sorted(glob.glob('debug_live/*_q0.png'))
all_margins, all_max, low_margin = [], [], 0
tested = 0
for qf in files:
    ts = os.path.basename(qf).split('_')[0]
    q_masks = [cv2.imread(f'debug_live/{ts}_q{i}.png', 0) for i in range(4)]
    b_masks = [cv2.imread(f'debug_live/{ts}_b{i}.png', 0) for i in range(4)]
    if any(m is None for m in q_masks) or any(m is None for m in b_masks):
        continue
    tested += 1
    scores = np.zeros((4, 4))
    for qi in range(4):
        for bi in range(4):
            scores[qi, bi] = compute_similarity(q_masks[qi], b_masks[bi], list(range(0, 360, 10)))
    margins = []
    for qi in range(4):
        s = np.sort(scores[qi])[::-1]
        margins.append(s[0] - s[1])
    all_margins.append(np.mean(margins))
    all_max.append(scores.max())
    if min(margins) < 0.03:
        low_margin += 1

print(f'Sesi teruji        : {tested}')
print(f'Rata-rata skor max : {np.mean(all_max):.3f}')
print(f'Rata-rata margin   : {np.mean(all_margins):.3f}')
print(f'Sesi ambigu (<0.03): {low_margin}/{tested} ({100*low_margin/tested:.0f}%)')
