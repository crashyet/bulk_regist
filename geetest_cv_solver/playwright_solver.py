import asyncio
import logging
import random
import requests
import cv2
import numpy as np

from .vision import (
    detect_badge_boxes,
    extract_prompt_drawing,
    extract_badge_drawing,
    match_prompts_to_badges,
)

logger = logging.getLogger(__name__)

# Selectors for GeeTest panel/wrapper (remains visible even when bg changes)
PANEL_SELECTORS = [
    "div[class*='geetest_panel']",
    "div[class*='geetest_popup']",
    "div[class*='geetest_wrap']",
    "div[class*='geetest_box']",
    ".geetest_panel",
    ".gcaptcha4_container",
]

# Selectors for error/failure states (GeeTest shows these on wrong answer)
ERROR_SELECTORS = [
    "div[class*='geetest_panel_error']",
    "div:has-text('Please try again')",
    "div:has-text('Verification failed')",
    "div:has-text('try again')",
]


async def _is_captcha_panel_visible(page) -> bool:
    """Check if ANY GeeTest panel/wrapper element is still visible."""
    for sel in PANEL_SELECTORS:
        try:
            loc = page.locator(sel).first
            if await loc.count() and await loc.is_visible():
                return True
        except Exception:
            continue
    return False


async def _has_error_state(page) -> bool:
    """Check if GeeTest is showing an error/failure message."""
    for sel in ERROR_SELECTORS:
        try:
            loc = page.locator(sel).first
            if await loc.count() and await loc.is_visible():
                return True
        except Exception:
            continue
    return False


async def solve_geetest_cv_playwright(page, timeout_seconds: int = 30) -> bool:
    """
    Pure OpenCV & Playwright GeeTest v4 Icon CAPTCHA Solver.
    
    Args:
        page: Playwright Page object.
        timeout_seconds: Max seconds to wait for modal & verification.
        
    Returns:
        bool: True if captcha solved and modal closed, False otherwise.
    """
    bg_loc = page.locator("div[class*='geetest_bg'], div[class*='geetest_item_wrap'], .geetest_bg").first
    hdr_loc = page.locator("div[class*='geetest_ques_tips'], .geetest_ques_tips").first
    sub_loc = page.locator("div[class*='geetest_commit'], div[class*='geetest_submit'], button[class*='geetest_commit'], button:has-text('OK'), .geetest_commit").first
    ref_loc = page.locator("div[class*='geetest_refresh'], a[class*='geetest_refresh'], .geetest_refresh").first

    max_attempts = 4
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            try:
                if await ref_loc.count() and await ref_loc.is_visible():
                    await ref_loc.click()
                    print(f"[GeeTest CV Solver] Attempt {attempt}: Clicked refresh button for new captcha.")
                    await asyncio.sleep(1.8)
            except Exception:
                pass

        try:
            await bg_loc.wait_for(state="visible", timeout=timeout_seconds * 1000)
        except Exception:
            # If bg never appears, check if panel is also gone (captcha might have been bypassed)
            if not await _is_captcha_panel_visible(page):
                return True
            return False

        await asyncio.sleep(0.5)

        bg_box = await bg_loc.bounding_box()
        if not bg_box:
            continue

        bg_bytes = await bg_loc.screenshot()
        im_bg = cv2.imdecode(np.frombuffer(bg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if im_bg is None:
            continue

        # Wait for the captcha image to fully load: half-loaded backgrounds
        # produce garbage badge boxes (badges mid-animation). Require box-size
        # consensus across two consecutive captures before proceeding.
        def _box_stability(img):
            bs = detect_badge_boxes(img)
            if len(bs) < 4:
                return False, []
            sides = [((b[2]-b[0])+(b[3]-b[1]))/2.0 for b in bs]
            med = float(np.median(sides))
            ok = sum(1 for s in sides if abs(s-med) <= 0.25*med) >= 3
            return ok, bs

        stable, _ = _box_stability(im_bg)
        if not stable:
            for _retry in range(4):
                await asyncio.sleep(0.6)
                bg_bytes2 = await bg_loc.screenshot()
                im_bg = cv2.imdecode(np.frombuffer(bg_bytes2, dtype=np.uint8), cv2.IMREAD_COLOR)
                if im_bg is None:
                    continue
                stable, _ = _box_stability(im_bg)
                if stable:
                    break
            if not stable:
                print(f"[GeeTest CV Solver] Attempt {attempt}: Captcha image never stabilized. Retrying...")
                continue

        # Persist the raw background for post-mortem debugging
        try:
            import os, time as _t
            if os.path.isdir("debug_live"):
                _ts_dbg = str(int(_t.time()))
                with open(os.path.join("debug_live", f"{_ts_dbg}_bg.png"), "wb") as fh:
                    fh.write(bg_bytes)
                print(f"[GeeTest CV Solver] bg size captured: {im_bg.shape[1]}x{im_bg.shape[0]}")
        except Exception:
            pass

        ss_h, ss_w, _ = im_bg.shape
        scale_x = bg_box["width"] / ss_w
        scale_y = bg_box["height"] / ss_h

        # 1. Detect target badges on background image
        body_boxes = detect_badge_boxes(im_bg)

        # Guard: must detect at least 4 badges, otherwise skip & refresh
        if len(body_boxes) < 4:
            print(f"[GeeTest CV Solver] Attempt {attempt}: Only found {len(body_boxes)} badges (need 4). Refreshing...")
            await asyncio.sleep(0.5)
            continue

        # 2. Extract prompt icons from header DOM elements
        q_matrices = []
        q_grays = []
        try:
            ques_imgs = await page.locator("div[class*='geetest_ques_tips'] img").all()
            if ques_imgs:
                for img_el in ques_imgs:
                    # Screenshot the RENDERED element instead of downloading its
                    # src: GeeTest image URLs return broken/all-black placeholders
                    # when fetched without proper session context.
                    try:
                        q_bytes = await img_el.screenshot(omit_background=True)
                    except Exception as e:
                        logger.debug(f"[GeeTest CV Solver] prompt img screenshot failed: {e}")
                        continue
                    q_im = cv2.imdecode(np.frombuffer(q_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    if q_im is None:
                        continue
                    # Validate: an all-black / all-white capture is garbage
                    gray_chk = cv2.cvtColor(q_im[:, :, :3], cv2.COLOR_BGR2GRAY) if q_im.ndim == 3 else q_im
                    if float(gray_chk.std()) < 5:
                        print(f"[GeeTest CV Solver] Skipping degenerate prompt capture (std={gray_chk.std():.1f})")
                        continue
                    m = extract_prompt_drawing(q_im)
                    if np.mean(m > 0) < 0.02:
                        continue
                    q_matrices.append(m)
                    qg = cv2.cvtColor(q_im[:, :, :3], cv2.COLOR_BGR2GRAY) if len(q_im.shape) == 3 and q_im.shape[2] >= 3 else q_im
                    q_grays.append(qg)
                if q_matrices:
                    print(f"[GeeTest CV Solver] Loaded {len(q_matrices)} valid prompt icons, detected {len(body_boxes)} badges.")
                    if len(q_matrices) < len(body_boxes):
                        # Some captures were degenerate; fall back to header slice
                        print("[GeeTest CV Solver] Prompt count < badge count, trying header fallback...")
        except Exception as e:
            logger.debug(f"[GeeTest CV Solver] DOM prompt image extraction error: {e}")

        # Fallback to header screenshot if DOM img elements were not captured
        if not q_matrices and await hdr_loc.count() and await hdr_loc.is_visible():
            try:
                hdr_bytes = await hdr_loc.screenshot()
                im_hdr = cv2.imdecode(np.frombuffer(hdr_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                h_h, h_w, _ = im_hdr.shape
                slice_w = h_w // 4
                for i in range(4):
                    crop = im_hdr[:, i * slice_w:(i + 1) * slice_w]
                    q_matrices.append(extract_prompt_drawing(crop))
            except Exception as e:
                logger.debug(f"[GeeTest CV Solver] Header screenshot fallback error: {e}")

        if not q_matrices:
            print(f"[GeeTest CV Solver] Attempt {attempt}: Could not load prompt icon images. Refreshing...")
            await asyncio.sleep(1)
            continue

        # 3. Extract target badge masks (+ grayscale crops for template matching)
        body_matrices = []
        b_grays = []
        for (x1, y1, x2, y2) in body_boxes:
            crop = im_bg[y1:y2, x1:x2]
            body_matrices.append(extract_badge_drawing(crop))
            b_grays.append(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))

        # 4. Match prompts to badges (returns assignment + confidence margin)
        matched_indices, min_margin = match_prompts_to_badges(
            q_matrices, body_matrices,
            q_grays=q_grays if len(q_grays) == len(q_matrices) else None,
            b_grays=b_grays,
        )

        print(f"[GeeTest CV Solver] Attempt {attempt}: confidence margin = {min_margin:.3f}")

        # Guard: prefer high-confidence submissions; refresh on ambiguity,
        # BUT never deadlock — always allow a best-guess click on the last
        # attempts so the solver actually takes action instead of looping
        # forever between detect -> refresh.
        CONFIDENT_MARGIN = 0.005
        AMBIGUITY_REFRESH_BUDGET = 2   # max refreshes caused by low confidence
        low_confidence = min_margin < CONFIDENT_MARGIN
        if low_confidence and attempt <= AMBIGUITY_REFRESH_BUDGET:
            print(f"[GeeTest CV Solver] Attempt {attempt}: Ambiguous matching (margin {min_margin:.3f}). Refreshing captcha...")
            if await ref_loc.count() and await ref_loc.is_visible():
                await ref_loc.click()
            await asyncio.sleep(1.0)
            continue
        elif low_confidence:
            print(f"[GeeTest CV Solver] Attempt {attempt}: Still ambiguous after refresh budget — submitting BEST-GUESS assignment (margin {min_margin:.3f})...")

        # Guard: matched_indices must have same count as q_matrices
        if len(matched_indices) < len(q_matrices):
            print(f"[GeeTest CV Solver] Attempt {attempt}: Matching incomplete ({len(matched_indices)}/{len(q_matrices)}). Refreshing...")
            await asyncio.sleep(0.5)
            continue

        ordered_boxes = [body_boxes[i] for i in matched_indices[:len(q_matrices)]]

        # 5. Execute Clicks in Exact Prompt Order Directly on CAPTCHA Background
        print(f"[GeeTest CV Solver] Attempt {attempt}: Clicking {len(ordered_boxes)} target icons in prompt order...")
        for idx, (x1, y1, x2, y2) in enumerate(ordered_boxes, 1):
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            jitter_x = random.uniform(-1.0, 1.0)
            jitter_y = random.uniform(-1.0, 1.0)

            rel_x = (cx + jitter_x) * scale_x
            rel_y = (cy + jitter_y) * scale_y

            abs_x = bg_box["x"] + rel_x
            abs_y = bg_box["y"] + rel_y

            # Click absolute coordinates on page for reliable canvas event firing
            await page.mouse.click(abs_x, abs_y)

            print(f"   -> Click icon #{idx} at ({abs_x:.1f}, {abs_y:.1f}) [rel: {rel_x:.1f}, {rel_y:.1f}]")
            await asyncio.sleep(0.15)

        # 6. Click Submit & Verify
        if await sub_loc.count() and await sub_loc.is_visible():
            await sub_loc.click()
            print("[GeeTest CV Solver] Clicked submit. Verifying...")
            await asyncio.sleep(1.8)
        else:
            print("[GeeTest CV Solver] Submit auto-triggered. Verifying...")
            await asyncio.sleep(1.5)

        # --- STRICT SUCCESS VERIFICATION ---
        # Check 1: Is the GeeTest background element gone?
        bg_gone = not (await bg_loc.count() and await bg_loc.is_visible())
        
        # Check 2: Is the entire GeeTest panel/wrapper gone?
        panel_gone = not await _is_captcha_panel_visible(page)
        
        # Check 3: Is there an error message visible?
        has_error = await _has_error_state(page)

        if has_error:
            # GeeTest showed error — definitely failed
            print(f"[GeeTest CV Solver] Attempt {attempt} failed: Error message detected. Retrying...")
            await asyncio.sleep(1.5)
            continue

        if bg_gone and panel_gone:
            # Both bg and panel are gone — truly solved
            print("[GeeTest CV Solver] ✓ Captcha solved successfully!")
            return True

        if bg_gone and not panel_gone:
            # bg is gone but panel is still there — could be transitioning or error
            # Wait a moment and recheck
            await asyncio.sleep(1.5)
            if not await _is_captcha_panel_visible(page):
                print("[GeeTest CV Solver] ✓ Captcha solved successfully!")
                return True
            else:
                print(f"[GeeTest CV Solver] Attempt {attempt} failed: Panel still visible after bg disappeared. Retrying...")
                continue

        print(f"[GeeTest CV Solver] Attempt {attempt} failed: Captcha modal is still open. Retrying...")
        await asyncio.sleep(1.5)

    return False
