import glob
import os
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

from geetest_cv_solver.vision import (
    extract_badge_drawing,
    extract_prompt_drawing,
    match_prompts_to_badges,
    count_holes,
)

# Badge crops mentah dari debug_captcha/crops
b_files = sorted(glob.glob('debug_captcha/crops/bg_crop_*.png'))
b_masks, b_grays = [], []
for f in b_files:
    im = cv2.imread(f)
    if im is not None:
        m = extract_badge_drawing(im)
        print(f'{os.path.basename(f)}: fill={np.mean(m>0):.2f} holes={count_holes(m)}')
        b_masks.append(m)
        b_grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
print(f'Badge masks : {len(b_masks)}')

# Prompt icons
q_files = sorted(glob.glob('debug_captcha/q*_clean.png'))
q_masks, q_grays = [], []
for f in q_files:
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if im is not None:
        q_masks.append(extract_prompt_drawing(im))
        qg = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY) if len(im.shape) == 3 and im.shape[2] >= 3 else im
        q_grays.append(qg)
print(f'Prompt masks: {len(q_masks)}')

if len(b_masks) == 4 and len(q_masks) >= 4:
    perm, margin = match_prompts_to_badges(
        q_masks[:4], b_masks[:4],
        q_grays=q_grays[:4], b_grays=b_grays[:4],
    )
    print()
    print(f'Assignment: {perm} | min_margin: {margin:.3f}')