import glob
import sys

sys.path.insert(0, '.')

import cv2
import numpy as np

sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02, edgeThreshold=15)
bf = cv2.BFMatcher()

# Prompt images (clean renders) - upscale 2x for more keypoints
prompts = []
for f in sorted(glob.glob('debug_captcha/q*_clean.png')):
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    g = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY) if len(im.shape) == 3 else im
    g2 = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    prompts.append((f, g2))

# Badge crops (photos) - enhance contrast
badges = []
for f in sorted(glob.glob('debug_captcha/crops/bg_crop_*.png')):
    im = cv2.imread(f)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    g = clahe.apply(g)
    g2 = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    badges.append((f, g2))

print('SIFT matching prompt -> badge (normalized):')
print('=' * 60)

# Precompute badge keypoints once
badge_kp = []
    for bf_name, bg_ in badges:
        kp2, des2 = sift.detectAndCompute(bg_, None)
    badge_kp.append((kp2, des2))

for qf, qg in prompts:
    kp1, des1 = sift.detectAndCompute(qg, None)
    scores = []
    for bi, (kp2, des2) in enumerate(badge_kp):
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            scores.append(0.0)
            continue
        matches = bf.knnMatch(des1, des2, k=2)
        good = sum(1 for m_n in matches if len(m_n) == 2 and m_n[0].distance < 0.8 * m_n[1].distance)
        # Normalize by badge keypoint count to remove the noisy-badge bias
        norm = good / np.sqrt(max(1, len(kp2)))
        scores.append(round(norm, 2))
    total = max(0.001, sum(scores))
    conf = [s / total for s in scores]
    best = int(np.argmax(scores))
    margin = sorted(conf)[-1] - sorted(conf)[-2] if len(conf) > 1 else 0
    print(f'{qf}:')
    print(f'  normalized scores: {scores}')
    print(f'  best=badge{best} | confidence={conf[best]:.2f} | margin={margin:.2f}')