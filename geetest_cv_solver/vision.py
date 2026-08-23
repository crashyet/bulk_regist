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

    for t_val in [240, 230, 220, 210, 200, 190, 180, 170, 160, 150, 140]:
        _, t_img = cv2.threshold(gray, t_val, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(t_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            ar = bw / float(max(1, bh))
            if 18 <= bw <= 95 and 18 <= bh <= 95 and 0.5 <= ar <= 1.8:
                cand = [bx, by, bx + bw, by + bh]
                if not is_duplicate_box(cand, all_candidates):
                    all_candidates.append(cand)
        if len(all_candidates) >= 4:
            break

    if len(all_candidates) < 4:
        thresh_adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        contours, _ = cv2.findContours(thresh_adapt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            ar = bw / float(max(1, bh))
            if 18 <= bw <= 95 and 18 <= bh <= 95 and 0.5 <= ar <= 1.8:
                cand = [bx, by, bx + bw, by + bh]
                if not is_duplicate_box(cand, all_candidates):
                    all_candidates.append(cand)

    if len(all_candidates) < 4:
        edges = cv2.Canny(gray, 30, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            ar = bw / float(max(1, bh))
            if 18 <= bw <= 95 and 18 <= bh <= 95 and 0.5 <= ar <= 1.8:
                cand = [bx, by, bx + bw, by + bh]
                if not is_duplicate_box(cand, all_candidates):
                    all_candidates.append(cand)

    # Size-consensus filtering: real GeeTest badges are uniform circles.
    # Keep only near-square candidates whose size is close to the median,
    # so random small blobs cannot displace genuine badges.
    def _side(b):
        return ((b[2] - b[0]) + (b[3] - b[1])) / 2.0

    squares = [b for b in all_candidates if 0.75 <= (b[2]-b[0])/max(1,(b[3]-b[1])) <= 1.33]
    pool = squares if len(squares) >= 4 else all_candidates

    if len(pool) > 4:
        med = float(np.median([_side(b) for b in pool]))
        tight = [b for b in pool if abs(_side(b) - med) <= 0.30 * med]
        if len(tight) >= 4:
            pool = tight
        else:
            pool.sort(key=lambda b: abs(_side(b) - med))
            pool = pool[:4]

    result = sorted(pool[:4], key=lambda b: (b[1], b[0]))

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
        # Glyph pixels are BOTH opaque AND dark; alpha-only grabs the full
        # square canvas (fill ~0.5-0.7) which destroys shape discrimination.
        mask = ((alpha > 128) & (gray < 200)).astype(np.uint8) * 255
    else:
        gray = cv2.cvtColor(q_im, cv2.COLOR_BGR2GRAY) if len(q_im.shape) == 3 else q_im
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # If the raw mask still fills most of its bbox, keep only the LARGEST
    # connected component (the glyph) and drop background blobs.
    frac = np.mean(mask > 0)
    if frac > 0.55:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = ((labels == biggest) * 255).astype(np.uint8)

    return normalize_and_center_mask(mask, target_size)


def _normalize(mask, target_size=(64, 64)):
    """Crop to bounding box of nonzero pixels, scale to fit, center on canvas."""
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


def extract_badge_drawing(crop_bgr, target_size=(64, 64)):
    """
    Extract icon glyph mask from a circular GeeTest badge crop.

    Strategy: evaluate BOTH Otsu polarities (glyph darker / lighter than face),
    keep only components that are small & centered inside the disc, then pick
    the polarity whose combined glyph looks like an actual icon:
      - total area between ~4% and ~50% of the disc
      - at least one valid component
    Falls back to Canny edges only if BOTH polarities fail.
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if len(crop_bgr.shape) == 3 else crop_bgr
    h, w = gray.shape[:2]

    # Circular ROI covering the badge face so page background can't leak in.
    roi = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(roi, (w // 2, h // 2), int(min(w, h) / 2) - 2, 255, -1)

    # Otsu computed ONLY from disc pixels (corners hold dark page background).
    disc_pixels = gray[roi > 0]
    thresh, _ = cv2.threshold(disc_pixels, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.erode(roi, kernel, iterations=3)   # kill edge-ring artifacts

    disc_area = float(np.count_nonzero(inner))

    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2)
    r_inner = (min(w, h) / 2.0) - 5.0
    central_zone = rr <= 0.88 * r_inner

    def build_mask(below: bool) -> np.ndarray:
        m = ((gray < thresh) if below else (gray >= thresh)) & (inner > 0)
        m = m.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        return m

    candidates = []  # (score, mask)
    for below in (True, False):
        m = build_mask(below)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        kept = np.zeros_like(m)
        n_kept = 0
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 10:
                continue
            comp = labels == i
            cy = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2.0
            cx = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2.0
            dist_center = np.sqrt((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2)
            if dist_center > 0.45 * min(w, h):
                continue
            kept[comp] = 255
            n_kept += 1

        if n_kept == 0:
            continue

        frac = np.count_nonzero(kept) / max(1.0, disc_area)

        # Glyph must be a minority of the disc face. Score peaks around 10-35%
        # coverage; reject empty (<3%) and face-filling (>50%) blobs.
        if frac < 0.03 or frac > 0.50:
            continue
        # Prefer mid-range coverage: triangular weight peaking at 0.20.
        cover_score = 1.0 - abs(frac - 0.20) / 0.30

        # Reward compactness: few large components beat speckle fields.
        comp_areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]
        big_frac = max(comp_areas) / float(sum(comp_areas))

        score = cover_score + 0.5 * big_frac
        candidates.append((score, kept))

    if candidates:
        candidates.sort(key=lambda t: t[0], reverse=True)
        best_mask = candidates[0][1]
    if not candidates:
        # Fallback 1: Canny edges inside disc, dilated into a silhouette.
        v = float(np.median(gray[roi > 0]))
        edges = cv2.Canny(gray, max(20, 0.66 * v), min(255, 1.33 * v))
        edges = cv2.bitwise_and(edges, edges, mask=roi)
        kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        best_mask = cv2.dilate(edges, kernel_d, iterations=1)
        if np.count_nonzero(best_mask) < 30:
            # Fallback 2: darkest quartile of the disc as a last resort —
            # guarantees a non-empty, glyph-biased mask for tiny/blurry crops.
            disc_vals = gray[inner > 0]
            if disc_vals.size:
                t_q = np.quantile(disc_vals, 0.25)
                best_mask = ((gray <= t_q) & (inner > 0)).astype(np.uint8) * 255

    out = _normalize(best_mask, target_size)
    if np.mean(out > 0) < 0.02:
        # Absolute guarantee: central disc region as generic silhouette
        h2, w2 = out.shape
        cv2.circle(out, (w2 // 2, h2 // 2), w2 // 4, 255, -1)
    return out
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


def count_holes(mask):
    """
    Count internal holes (topology signal, rotation-invariant).
    A hole = a connected white region in the inverted mask that does NOT
    touch the image border. (findContours on inverted masks is unreliable
    for this, so we use connected components instead.)
    """
    inv = (255 - mask)
    h, w = mask.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    holes = 0
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if not touches_border and area >= 4:
            holes += 1
    return holes


def radial_profile(mask, n_bins=36):
    """
    Rotation-invariant radial occupancy profile.
    For each radius ring around centroid, compute fraction of mask pixels.
    Captures silhouette 'thickness distribution' far better than Hu moments.
    """
    ys, xs = np.nonzero(mask > 0)
    if len(xs) < 10:
        return np.zeros(n_bins)
    cy, cx = ys.mean(), xs.mean()
    r = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
    r_max = r.max()
    if r_max <= 0:
        return np.zeros(n_bins)
    bins = np.clip((r / r_max * n_bins).astype(int), 0, n_bins - 1)
    total_per_bin = np.bincount(bins, minlength=n_bins)
    # Normalize by ring area so large outer rings don't dominate
    rr = np.arange(n_bins) + 0.5
    ring_area = ((rr + 0.5) ** 2 - (rr - 0.5) ** 2) * np.pi
    profile = total_per_bin / (ring_area * len(xs) / max(1e-6, np.pi * r_max ** 2))
    return profile / (profile.max() + 1e-9)


def shape_feature_vector(mask):
    """
    Rotation-invariant feature vector:
    [radial profile (36), fill ratio, hole count norm, aspect ratio]
    """
    prof = radial_profile(mask, 36)
    fill = float(np.mean(mask > 0))
    holes = min(count_holes(mask), 4) / 4.0

    coords = cv2.findNonZero(mask)
    aspect = 1.0
    if coords is not None:
        _, _, w, h = cv2.boundingRect(coords)
        aspect = min(w, h) / float(max(1, max(w, h)))

    return np.concatenate([prof, [fill, holes, aspect]])


def contour_chamfer_sim(q_mask, b_mask):
    """
    Symmetric chamfer distance between OUTER contours.
    Fair comparison between a thin-stroke prompt drawing and a thick
    badge silhouette: their outer outlines follow the same shape.
    """
    qc, _ = cv2.findContours(q_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    bc, _ = cv2.findContours(b_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not qc or not bc:
        return 0.0
    qp = max(qc, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    bp = max(bc, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)

    def resample(pts, n=64):
        if len(pts) == 0:
            return pts
        idx = np.linspace(0, len(pts) - 1, n).astype(int)
        return pts[idx]

    qp, bp = resample(qp), resample(bp)
    d1 = np.sqrt(((qp[:, None, :] - bp[None, :, :]) ** 2).sum(-1)).min(1).mean()
    d2 = np.sqrt(((bp[:, None, :] - qp[None, :, :]) ** 2).sum(-1)).min(1).mean()
    diag = float(np.hypot(*q_mask.shape))
    return float(np.exp(-3.0 * (d1 + d2) / diag))


def soft_iou(q_mask, b_mask):
    """
    Distance-transform based soft IoU.
    Prompt icons are thin strokes while badges are thick silhouettes;
    hard pixel IoU between them is always low & uniform. Soft IoU measures
    how close every q-pixel is to the b-region (and vice versa), which is
    tolerant of stroke-thickness mismatch but still shape-sensitive.
    """
    qb = q_mask > 0
    bb = b_mask > 0
    if not qb.any() or not bb.any():
        return 0.0

    dist_to_b = cv2.distanceTransform((~bb).astype(np.uint8), cv2.DIST_L2, 3)
    dist_to_q = cv2.distanceTransform((~qb).astype(np.uint8), cv2.DIST_L2, 3)

    # Mean distance from each mask's pixels to the other region,
    # normalized by image diagonal so scores are comparable across sizes.
    diag = np.hypot(*q_mask.shape)
    d_qb = dist_to_b[qb].mean() / diag   # q pixels -> b region
    d_bq = dist_to_q[bb].mean() / diag   # b pixels -> q region

    return float(np.exp(-3.0 * (d_qb + d_bq)))


def _edge_map(gray):
    """Canny edge map; plain backgrounds produce no edges and cannot dominate."""
    v = np.median(gray)
    lo = int(max(0, 0.66 * v))
    hi = int(min(255, 1.33 * v))
    return cv2.Canny(gray, lo, hi)


def template_match_sim(q_gray, b_gray, angles):
    """
    Edge-based normalized cross-correlation between the PROMPT IMAGE and the
    BADGE CROP, searching over rotations of the prompt.
    Matching is done on Canny EDGE maps of the central badge area only (excluding border ring).
    """
    bh, bw = b_gray.shape[:2]

    # Mask out badge outer ring to erase circular border edges
    mask_inner = np.zeros((bh, bw), dtype=np.uint8)
    cv2.circle(mask_inner, (bw // 2, bh // 2), int(min(bw, bh) * 0.42), 255, -1)
    b_gray_clean = b_gray.copy()
    b_gray_clean[mask_inner == 0] = 128  # neutral fill outside ROI

    b_edges = _edge_map(b_gray_clean)

    best = 0.0
    for ang in angles[::2]:  # 20 deg step
        q_rot = q_gray if ang == 0 else rotate_mask(q_gray, ang)
        qh, qw = q_rot.shape[:2]
        for scale_factor in [0.60, 0.70, 0.80]:
            scale = min(bw / float(qw), bh / float(qh)) * scale_factor
            if scale <= 0:
                continue
            nw, nh = max(8, int(round(qw * scale))), max(8, int(round(qh * scale)))
            if nh > bh or nw > bw:
                continue
            q_s = cv2.resize(q_rot, (nw, nh))
            q_edges = _edge_map(q_s)
            res = cv2.matchTemplate(b_edges, q_edges, cv2.TM_CCOEFF_NORMED)
            if res is not None and res.size > 0:
                best = max(best, float(res.max()))
    return max(0.0, best)


def sift_match_sim(q_gray, b_gray):
    """
    SIFT + ORB Multi-Scale Feature Keypoint Matcher.
    Calculates exact keypoint correspondences invariant to 360-deg rotation and scale.
    """
    try:
        bh, bw = b_gray.shape[:2]
        qh, qw = q_gray.shape[:2]

        # Crop central ROI of badge to remove background noise
        mask_inner = np.zeros((bh, bw), dtype=np.uint8)
        cv2.circle(mask_inner, (bw // 2, bh // 2), int(min(bw, bh) * 0.42), 255, -1)
        b_crop = cv2.bitwise_and(b_gray, b_gray, mask=mask_inner)

        # 1. Try SIFT
        sift = cv2.SIFT_create(nfeatures=200, edgeThreshold=10)
        kp1, des1 = sift.detectAndCompute(q_gray, None)
        kp2, des2 = sift.detectAndCompute(b_crop, None)

        score_sift = 0.0
        if des1 is not None and des2 is not None and len(des1) >= 2 and len(des2) >= 2:
            bf = cv2.BFMatcher(cv2.NORM_L2)
            matches = bf.knnMatch(des1, des2, k=2)
            good = [m for m_tuple in matches if len(m_tuple) == 2 for m, n in [m_tuple] if m.distance < 0.75 * n.distance]
            score_sift = float(len(good)) / float(max(1, min(len(des1), len(des2))))

        # 2. Try ORB as backup
        orb = cv2.ORB_create(nfeatures=300)
        kp1_o, des1_o = orb.detectAndCompute(q_gray, None)
        kp2_o, des2_o = orb.detectAndCompute(b_crop, None)

        score_orb = 0.0
        if des1_o is not None and des2_o is not None and len(des1_o) >= 2 and len(des2_o) >= 2:
            bf_o = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches_o = bf_o.match(des1_o, des2_o)
            good_o = [m for m in matches_o if m.distance < 45]
            score_orb = float(len(good_o)) / float(max(1, min(len(des1_o), len(des2_o))))

        return max(score_sift, score_orb)
    except Exception:
        return 0.0


def compute_similarity(q_mask, b_mask, angles):
    """
    Multi-metric shape similarity across 360-degree rotations:
    1. Rotational Soft IoU (tolerant of stroke thickness differences)
    2. Rotational Contour Chamfer Distance (outline shape match)
    3. Rotational Silhouette IoU (overall filled body match)
    4. Topological Hole & Radial Feature similarity
    """
    q_fill = to_filled_silhouette(q_mask)
    b_fill = to_filled_silhouette(b_mask)

    best_soft = 0.0
    best_chamfer = 0.0
    best_sil_iou = 0.0

    for ang in angles:
        q_rot = rotate_mask(q_mask, ang)
        q_fill_rot = rotate_mask(q_fill, ang)

        # 1. Soft IoU
        s = soft_iou(q_rot, b_mask)
        if s > best_soft:
            best_soft = s

        # 2. Chamfer Distance
        c = contour_chamfer_sim(q_rot, b_mask)
        if c > best_chamfer:
            best_chamfer = c

        # 3. Filled Silhouette IoU
        inter = np.logical_and(q_fill_rot > 0, b_fill > 0).sum()
        union = np.logical_or(q_fill_rot > 0, b_fill > 0).sum()
        sil_iou = float(inter) / float(max(1, union))
        if sil_iou > best_sil_iou:
            best_sil_iou = sil_iou

    # 4. Feature Vector Distance (Radial profile + Holes)
    q_feat = shape_feature_vector(q_mask)
    b_feat = shape_feature_vector(b_mask)
    feat_dist = np.linalg.norm(q_feat - b_feat)
    feat_sim = 1.0 / (1.0 + feat_dist)

    combined = 0.40 * best_soft + 0.30 * best_chamfer + 0.20 * best_sil_iou + 0.10 * feat_sim
    # Penalize degenerate masks (empty or face-filling blobs) so they can never win
    q_frac = float(np.mean(q_mask > 0))
    b_frac = float(np.mean(b_mask > 0))
    if q_frac < 0.02 or b_frac < 0.02 or q_frac > 0.85 or b_frac > 0.85:
        return 0.0
    return combined


def match_prompts_to_badges(q_matrices, body_matrices, angles=None,
                            q_grays=None, b_grays=None):
    """
    Match prompt icons to badge targets using rotational shape metrics
    with global optimal Hungarian assignment.
    """
    if angles is None:
        angles = list(range(0, 360, 10))

    num_q = len(q_matrices)
    num_b = len(body_matrices)
    scores = np.zeros((num_q, num_b))

    for qi in range(num_q):
        for bi in range(num_b):
            s_shape = compute_similarity(q_matrices[qi], body_matrices[bi], angles)
            if q_grays is not None and b_grays is not None:
                s_tm = template_match_sim(q_grays[qi], b_grays[bi], angles)
                s_sift = sift_match_sim(q_grays[qi], b_grays[bi])
                s_lp = logpolar_match_sim(q_grays[qi], b_grays[bi])
                s = 0.35 * s_shape + 0.15 * s_tm + 0.05 * s_sift + 0.45 * s_lp
            else:
                s = s_shape
            scores[qi, bi] = s

    print(f"[CV Debug] Score matrix:\n{np.round(scores, 3)}")

    # Save debug masks
    if os.path.isdir(DEBUG_DIR):
        ts = int(time.time())
        for qi in range(num_q):
            _save_debug(f"{ts}_q{qi}.png", q_matrices[qi])
            if q_grays is not None and qi < len(q_grays):
                _save_debug(f"{ts}_qraw{qi}.png", q_grays[qi])
        for bi in range(num_b):
            _save_debug(f"{ts}_b{bi}.png", body_matrices[bi])
            if b_grays is not None and bi < len(b_grays):
                _save_debug(f"{ts}_braw{bi}.png", b_grays[bi])

    # Global optimal assignment
    best_sum = -1.0
    best_perm = list(range(min(num_q, num_b)))

    for perm in itertools.permutations(range(num_b), min(num_q, num_b)):
        total = sum(scores[i, perm[i]] for i in range(len(perm)))
        if total > best_sum:
            best_sum = total
            best_perm = list(perm)

    # Confidence: per-row margin between chosen badge and runner-up
    margins = []
    for qi in range(len(best_perm)):
        row = scores[qi].copy()
        chosen = row[best_perm[qi]]
        row[best_perm[qi]] = -np.inf
        margins.append(chosen - row.max())
    min_margin = float(min(margins)) if margins else 0.0

    print(f"[CV Debug] Assignment: {best_perm} (total={best_sum:.3f}, min_margin={min_margin:.3f})")
    return best_perm, min_margin


# Backward-compatible alias
normalize_and_center_mask = _normalize


def logpolar_match_sim(q_gray, b_gray):
    """
    Rotation-invariant matching via log-polar transform of edge maps.
    Rotation of the source image == circular shift in log-polar space,
    so phase correlation finds the rotation angle AND yields a sharp
    peak only when shapes truly correspond.
    Returns similarity in [0, 1].
    """
    try:
        bh, bw = b_gray.shape[:2]

        # Central ROI of badge, ring removed
        mask_inner = np.zeros((bh, bw), dtype=np.uint8)
        cv2.circle(mask_inner, (bw // 2, bh // 2), int(min(bw, bh) * 0.44), 255, -1)
        b_roi = cv2.bitwise_and(b_gray, b_gray, mask=mask_inner)

        def _prep(img, size=(128, 128)):
            im = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            # Circular mask BEFORE edges: keeps rotation purely angular in
            # log-polar space (square corners would shift radially too).
            cmask = np.zeros(size, np.uint8)
            cv2.circle(cmask, (size[0] // 2, size[1] // 2), size[0] // 2 - 4, 255, -1)
            im = np.where(cmask > 0, im, 128).astype(np.uint8)
            v = float(np.median(im))
            lo, hi = max(0, 0.66 * v), min(255, 1.33 * v)
            e = cv2.Canny(im, lo, hi)
            e = cv2.GaussianBlur(e.astype(np.float32), (5, 5), 1.2)
            return e

        q_e = _prep(q_gray)
        b_e = _prep(b_roi)

        center = (64, 64)
        q_lp = cv2.warpPolar(q_e, (256, 128), center, 180, cv2.WARP_POLAR_LOG)
        b_lp = cv2.warpPolar(b_e, (256, 128), center, 180, cv2.WARP_POLAR_LOG)

        # Phase correlation over (log-r, theta): circular shift in theta = rotation
        (shift_x, shift_y), response = cv2.phaseCorrelate(b_lp, q_lp)
        resp = float(max(0.0, min(1.0, response)))

        # Alignment quality: after removing the rotational shift, correlate again.
        # warpPolar dsize (256,128): x=rho (256), y=angle (128). Rotation of the
        # source shifts the ANGLE axis (y), so shift_y is the rotation.
        M = np.float32([[1, 0, 0], [0, 1, -shift_y % 128]])
        q_lp_aligned = cv2.warpAffine(q_lp, M, (256, 128))
        b64 = b_lp.astype(np.float64)
        q64 = q_lp_aligned.astype(np.float64)
        denom = np.sqrt((b64 ** 2).sum() * (q64 ** 2).sum()) + 1e-9
        ncc = float((b64 * q64).sum() / denom)
        ncc = max(0.0, min(1.0, (ncc + 1.0) / 2.0))

        return float(max(0.0, 0.5 * resp + 0.5 * ncc))
    except Exception:
        return 0.0
