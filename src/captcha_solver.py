"""
Modul CAPTCHA Solver terpadu berbasis Pure Computer Vision (OpenCV + Playwright).
Menggunakan modul geetest_cv_solver standalone untuk menyelesaikan GeeTest v4 Icon CAPTCHA.
"""

import logging
from typing import Optional
from geetest_cv_solver import solve_geetest_cv_playwright

logger = logging.getLogger("captcha_solver")


async def solve_geetest_with_vision(page, timeout_seconds: int = 30) -> bool:
    """
    Fungsi penyelesaian GeeTest v4 Icon CAPTCHA via Pure OpenCV & Playwright.
    """
    return await solve_geetest_cv_playwright(page, timeout_seconds=timeout_seconds)


async def auto_solve_geetest(
    page,
    intercept_solver: Optional[object] = None,
    timeout_seconds: int = 30,
) -> bool:
    """
    Fungsi terpadu penanganan CAPTCHA GeeTest v4 menggunakan Pure OpenCV UI Solver.
    """
    print("[CAPTCHA Solver] Memulai penyelesaian CAPTCHA GeeTest v4 via Pure CV...")
    return await solve_geetest_cv_playwright(page, timeout_seconds=timeout_seconds)
