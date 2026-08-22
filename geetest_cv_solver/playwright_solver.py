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

    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            # Click refresh button on GeeTest modal to get a fresh captcha challenge
            ref_loc = page.locator("div[class*='geetest_refresh'], a[class*='geetest_refresh'], .geetest_refresh").first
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
        try:
            ques_imgs = await page.locator("div[class*='geetest_ques_tips'] img").all()
            if ques_imgs:
                for img_el in ques_imgs:
                    src = await img_el.get_attribute("src")
                    if src:
                        q_bytes = await asyncio.to_thread(
                            lambda s=src: requests.get(s, timeout=5).content
                        )
                        q_im = cv2.imdecode(np.frombuffer(q_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                        if q_im is not None:
                            q_matrices.append(extract_prompt_drawing(q_im))
                if q_matrices:
                    print(f"[GeeTest CV Solver] Loaded {len(q_matrices)} prompt icons, detected {len(body_boxes)} badges.")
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

        # 3. Extract target badge masks
        body_matrices = []
        for (x1, y1, x2, y2) in body_boxes:
            crop = im_bg[y1:y2, x1:x2]
            body_matrices.append(extract_badge_drawing(crop))

        # 4. Match prompts to badges
        matched_indices = match_prompts_to_badges(q_matrices, body_matrices)

        # Guard: matched_indices must have same count as q_matrices
        if len(matched_indices) < len(q_matrices):
            print(f"[GeeTest CV Solver] Attempt {attempt}: Matching incomplete ({len(matched_indices)}/{len(q_matrices)}). Refreshing...")
            await asyncio.sleep(0.5)
            continue

        ordered_boxes = [body_boxes[i] for i in matched_indices[:len(q_matrices)]]

        # 5. Execute Mouse Clicks in Exact Prompt Order
        print(f"[GeeTest CV Solver] Attempt {attempt}: Clicking {len(ordered_boxes)} target icons in prompt order...")
        for idx, (x1, y1, x2, y2) in enumerate(ordered_boxes, 1):
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            jitter_x = random.uniform(-1.5, 1.5)
            jitter_y = random.uniform(-1.5, 1.5)

            click_x = bg_box["x"] + (cx + jitter_x) * scale_x
            click_y = bg_box["y"] + (cy + jitter_y) * scale_y

            await page.mouse.click(click_x, click_y)
            print(f"   -> Click icon #{idx} at ({click_x:.1f}, {click_y:.1f})")
            await asyncio.sleep(0.4)

        # 6. Click Submit & Verify
        if await sub_loc.count() and await sub_loc.is_visible():
            await sub_loc.click()
            print("[GeeTest CV Solver] Clicked submit. Verifying...")
            await asyncio.sleep(2.5)
        else:
            print("[GeeTest CV Solver] Submit auto-triggered. Verifying...")
            await asyncio.sleep(2.0)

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
