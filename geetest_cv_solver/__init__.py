"""
GeeTest v4 Standalone Computer Vision (CV) Icon CAPTCHA Solver.
Zero external ML dependencies - pure OpenCV & Playwright.
"""

from .playwright_solver import solve_geetest_cv_playwright
from .vision import (
    detect_badge_boxes,
    extract_prompt_drawing,
    extract_badge_drawing,
    rotate_mask,
    match_prompts_to_badges,
)

__all__ = [
    "solve_geetest_cv_playwright",
    "detect_badge_boxes",
    "extract_prompt_drawing",
    "extract_badge_drawing",
    "rotate_mask",
    "match_prompts_to_badges",
]
