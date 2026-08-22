import cv2
import numpy as np
import itertools
import logging
import os
import time

logger = logging.getLogger(__name__)

DEBUG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "debug_live")


def _save_debug(name, img):
    """Save debug image if debug_live/ directory exists."""
    if os.path.isdir(DEBUG_DIR):
        try:
            cv2.imwrite(os.path.join(DEBUG_DIR, name), img)
        except Exception:
            pass


def is_duplicate_box(new_box, existing_boxes, min_center_dist=30):
    cx1 = (new_box[0] + new_box[2]) / 2.0
    cy1 = (new_box[1] + new_box[3]) / 2.0
    for eb in existing_boxes:
        cx2 = (eb[0] + eb[2]) / 2.0
        cy2 = (eb[1] + eb[3]) / 2.0
        if np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) < min_center_dist:
            return True
    return False


def detect_badge_boxes(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if len(image_bgr.shape) == 3 else image_bgr
    all_candidates = []

    for t_val in [230, 220, 210, 200, 190, 180, 170, 160]:
        _, t_img = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(t_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            ar = bw / float(max(1, bh))
            if 22 <= bw <= 90 and 22 <= bh <= 90 and 0.6 <= ar <= 1.6:
                cand = [bx, by, bx + bw, by + bh]
                if not is_duplicate_box(cand, all_candidates):
                    all_candidates.append(cand)
        if len(all_candidates) >= 4:
            break

    if len(all_candidates) < 4:
        edges = cv2.Canny(gray, 40, 140)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            ar = bw / float(max(1, bh))
            if 22 <= bw <= 90 and 22 <= bh <= 90 and 0.6 <= ar <= 1.6:
                cand = [bx, by, bx + bw, by + bh]
                if not is_duplicate_box(cand, all_candidates):
                    all_candidates.append(cand)

    all_candidates.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    result = all_candidates[:4]

    if os.path.isdir(DEBUG_DIR):
        debug_img = image_bgr.copy()
        for i, (x1, y1, x2, y2) in enumerate(result):
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(debug_img, f"B{i}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        _save_debug("detected_boxes.jpg", debug_img)

    return result


def normalize_and_center_mask(mask, target_size=(64, 64)):
    coords = cv2.findNonZero(mask)
    if coords is None:
        return np.zeros(target_size, dtype=np.uint8)

    bx, by, bw, bh = cv2.boundingRect(coords)
    crop = mask[by:by + bh, bx:bx + bw]
    ch, cw = crop.shape[:2]
    max_dim = max(ch, cw)
    if max_dim <= 0:
        return np.zeros(target_size, dtype=np.uint8)

    scale = (target_size[0] - 8) / float(max_dim)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros(target_size, dtype=np.uint8)
    off_x = (target_size[0] - new_w) // 2
    off_y = (target_size[1] - new_h) // 2
    canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized
    _, out = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)
    return out


def extract_prompt_drawing(q_im, target_size=(64, 64)):
    """Extract binary mask for prompt icon."""
    if len(q_im.shape) == 3 and q_im.shape[2] == 4:
        alpha = q_im[:, :, 3]
        bgr = q_im[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mask = ((alpha > 50) & (gray < 220)).astype(np.uint8) * 255
    else:
        gray = cv2.cvtColor(q_im, cv2.COLOR_BGR2GRAY) if len(q_im.shape) == 3 else q_im
        mask = (gray < 220).astype(np.uint8) * 255
    return normalize_and_center_mask(mask, target_size)


def extract_badge_drawing(crop_bgr, target_size=(64, 64)):
    """Extract white silhouette mask from badge crop."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if len(crop_bgr.shape) == 3 else crop_bgr
    raw_white = (gray > 170).astype(np.uint8) * 255
    # Fill to solid silhouette
    contours, _ = cv2.findContours(raw_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(raw_white)
    if contours:
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [c], -1, 255, cv2.FILLED)
    return normalize_and_center_mask(filled, target_size)


def rotate_mask(mask, angle):
    (h, w) = mask.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)


def to_filled_silhouette(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def shape_feature_vector(mask):
    """
    Compute rotation-invariant shape feature vector:
    [circularity, solidity, extent, hu0, hu1, hu2, hu3]
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(7)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 5:
        return np.zeros(7)

    perim = cv2.arcLength(c, True)
    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull)
    x, y, w, h = cv2.boundingRect(c)

    circularity = 4 * np.pi * area / (perim * perim) if perim > 0 else 0
    solidity = area / max(1, hull_area)
    extent = area / max(1, w * h)

    moments = cv2.moments(c)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = np.array([-np.sign(h) * np.log10(max(abs(h), 1e-10)) for h in hu[:4]])

    return np.concatenate([[circularity, solidity, extent], hu_log])


def compute_similarity(q_mask, b_mask, angles):
    """
    Multi-metric similarity combining:
    1. Shape feature vector distance (Hu moments + geometric features) - rotation invariant
    2. Rotational IoU on filled silhouettes - pixel-level confirmation
    """
    # Filled silhouettes for both
    q_filled = to_filled_silhouette(q_mask)
    b_filled = b_mask  # Badge is already filled silhouette

    # --- Metric 1: Shape Feature Vector Distance (rotation invariant) ---
    q_feat = shape_feature_vector(q_filled)
    b_feat = shape_feature_vector(b_filled)
    feat_dist = np.linalg.norm(q_feat - b_feat)
    feat_sim = 1.0 / (1.0 + feat_dist)

    # --- Metric 2: Best Rotational IoU ---
    kernel = np.ones((3, 3), np.uint8)
    b_dil = cv2.dilate(b_filled, kernel, iterations=1)

    best_iou = 0.0
    for ang in angles:
        q_rot = rotate_mask(q_filled, ang)
        q_rot_dil = cv2.dilate(q_rot, kernel, iterations=1)
        inter = np.logical_and(q_rot_dil > 0, b_dil > 0).sum()
        union = np.logical_or(q_rot_dil > 0, b_dil > 0).sum()
        iou = inter / float(max(1, union))
        best_iou = max(best_iou, iou)

    # --- Metric 3: cv2.matchShapes (Hu moment distance) ---
    hu_sim = 0.0
    qc, _ = cv2.findContours(q_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bc, _ = cv2.findContours(b_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if qc and bc:
        qc = max(qc, key=cv2.contourArea)
        bc = max(bc, key=cv2.contourArea)
        if cv2.contourArea(qc) > 5 and cv2.contourArea(bc) > 5:
            d = cv2.matchShapes(qc, bc, cv2.CONTOURS_MATCH_I1, 0)
            hu_sim = 1.0 / (1.0 + d)

    # Weighted combination - feature vector gets highest weight (most discriminative)
    combined = 0.45 * feat_sim + 0.30 * best_iou + 0.25 * hu_sim
    return combined


def match_prompts_to_badges(q_matrices, body_matrices, angles=None):
    """
    Match prompt icons to badge targets using multi-metric similarity
    with global optimal permutation assignment.
    """
    if angles is None:
        angles = list(range(0, 360, 10))

    num_q = len(q_matrices)
    num_b = len(body_matrices)
    scores = np.zeros((num_q, num_b))

    for qi in range(num_q):
        for bi in range(num_b):
            scores[qi, bi] = compute_similarity(q_matrices[qi], body_matrices[bi], angles)

    print(f"[CV Debug] Score matrix:\n{np.round(scores, 3)}")

    # Save debug masks
    if os.path.isdir(DEBUG_DIR):
        ts = int(time.time())
        for qi in range(num_q):
            _save_debug(f"{ts}_q{qi}.png", q_matrices[qi])
        for bi in range(num_b):
            _save_debug(f"{ts}_b{bi}.png", body_matrices[bi])

    # Global optimal assignment
    best_sum = -1.0
    best_perm = list(range(min(num_q, num_b)))

    for perm in itertools.permutations(range(num_b), min(num_q, num_b)):
        total = sum(scores[i, perm[i]] for i in range(len(perm)))
        if total > best_sum:
            best_sum = total
            best_perm = list(perm)

    print(f"[CV Debug] Assignment: {best_perm} (total={best_sum:.3f})")
    return best_perm
