"""
Modul CAPTCHA Solver menggunakan Computer Vision (OpenCV & YOLOv8)
Memroses screenshot GeeTest Icon-Click/Shape-Select untuk mendeteksi koordinat (x, y) dan melakukan klik otomatis.
"""

import asyncio
import io
import os
import logging
from pathlib import Path
from typing import List, Tuple, Optional

logger = logging.getLogger("captcha_solver")

try:
    import cv2
    import numpy as np
    from PIL import Image
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class OpenCVCaptchaSolver:
    """Solver berbasis OpenCV Feature & Template Matching."""

    def __init__(self) -> None:
        if not CV2_AVAILABLE:
            raise RuntimeError("Library opencv-python, numpy, dan pillow diperlukan.")

    def find_matches(self, full_image_bytes: bytes) -> List[Tuple[int, int]]:
        """
        Memotong gambar header petunjuk & gambar latar belakang utama,
        lalu menghitung koordinat (x, y) kecocokan ikon.
        """
        # Load image dari bytes
        img_np = np.frombuffer(full_image_bytes, np.uint8)
        img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

        if img is None:
            return []

        h, w, _ = img.shape
        # Asumsi header prompt berada di 25% teratas gambar modal
        header_height = int(h * 0.28)
        header = img[0:header_height, 0:w]
        body = img[header_height:h, 0:w]

        # Konversi ke Grayscale untuk matching
        body_gray = cv2.cvtColor(body, cv2.COLOR_BGR2GRAY)
        header_gray = cv2.cvtColor(header, cv2.COLOR_BGR2GRAY)

        # Temukan kontur ikon di header
        _, thresh = cv2.threshold(header_gray, 200, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Sort kontur dari kiri ke kanan (urutan 4 ikon)
        icon_boxes = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if 15 <= bw <= 60 and 15 <= bh <= 60:
                icon_boxes.append((x, y, bw, bh))

        icon_boxes.sort(key=lambda b: b[0])

        results = []
        for (ix, iy, ibw, ibh) in icon_boxes[:4]:
            icon_crop = header_gray[iy:iy+ibh, ix:ix+ibw]
            if icon_crop.shape[0] < 5 or icon_crop.shape[1] < 5:
                continue

            # Template matching di gambar utama (body)
            res = cv2.matchTemplate(body_gray, icon_crop, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)

            # Koordinat titik tengah ikon di body
            center_x = max_loc[0] + ibw // 2
            center_y = header_height + max_loc[1] + ibh // 2
            results.append((center_x, center_y))

        return results


class YoloCaptchaSolver:
    """Solver berbasis YOLOv8 Object Detection."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        if not YOLO_AVAILABLE:
            raise RuntimeError("Library ultralytics tidak terpasang. Install via pip install ultralytics.")
        
        weights = model_path or os.environ.get("YOLO_MODEL_PATH", "yolov8n.pt")
        self.model = YOLO(weights)

    def detect_icons(self, image_bytes: bytes) -> List[Tuple[int, int]]:
        """Mendeteksi bounding box ikon pada gambar menggunakan model YOLO."""
        img_np = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

        results = self.model.predict(img, verbose=False)
        boxes_coords = []

        for r in results:
            for b in r.boxes:
                xyxy = b.xyxy[0].tolist()
                x_center = int((xyxy[0] + xyxy[2]) / 2)
                y_center = int((xyxy[1] + xyxy[3]) / 2)
                boxes_coords.append((x_center, y_center))

        return boxes_coords[:4]


async def solve_geetest_with_vision(page, timeout_seconds: int = 30) -> bool:
    """
    Fungsi utama untuk mendeteksi modal GeeTest di Playwright page,
    mengambil screenshot, menghitung koordinat (x, y) ikon, dan mengeklik berurutan.
    """
    captcha_selectors = [
        "div:has-text('Select in this order')",
        "div:has-text('Select in order')",
        "div:has-text('Please click')",
        "div[class*='geetest_popup']",
        "div[class*='geetest']",
        ".geetest_holder",
        ".geetest_panel",
        ".geetest_wrap",
        ".geetest_window",
        ".gcaptcha4_container",
    ]


    modal_element = None
    for sel in captcha_selectors:
        try:
            loc = page.locator(sel).first
            if await loc.count() and await loc.is_visible():
                modal_element = loc
                break
        except Exception:
            continue

    if not modal_element:
        return False

    print("\n[YOLO/CV Solver] Modal GeeTest terdeteksi! Memulai analisis Computer Vision...")
    box = await modal_element.bounding_box()
    if not box:
        return False

    screenshot_bytes = await modal_element.screenshot()

    coords = []
    # 1. Coba YOLOv8 jika model weights tersedia
    yolo_weights = os.environ.get("YOLO_MODEL_PATH")
    if YOLO_AVAILABLE and yolo_weights and Path(yolo_weights).exists():
        try:
            solver = YoloCaptchaSolver(yolo_weights)
            coords = solver.detect_icons(screenshot_bytes)
            print(f"[YOLO Solver] Terdeteksi {len(coords)} koordinat via YOLOv8.")
        except Exception as e:
            print(f"[YOLO Warning] Deteksi YOLO gagal ({e}). Beralih ke OpenCV...")

    # 2. Fallback ke OpenCV Template Matching
    if not coords and CV2_AVAILABLE:
        try:
            cv_solver = OpenCVCaptchaSolver()
            coords = cv_solver.find_matches(screenshot_bytes)
            print(f"[OpenCV Solver] Terdeteksi {len(coords)} koordinat via OpenCV Feature Matching.")
        except Exception as e:
            print(f"[OpenCV Warning] Deteksi OpenCV gagal: {e}")

    # 3. Klik koordinat jika ditemukan
    if coords:
        print(f"[CV Solver] Mengeklik {len(coords)} titik koordinat secara berurutan...")
        for idx, (cx, cy) in enumerate(coords, 1):
            click_x = box["x"] + cx
            click_y = box["y"] + cy
            await page.mouse.click(click_x, click_y)
            print(f"   -> Klik ikon ke-{idx} di koordinat ({click_x:.1f}, {click_y:.1f})")
            await asyncio.sleep(0.4)

        # Klik tombol OK
        ok_btn = page.locator("button:has-text('OK'), div[class*='geetest'] button").first
        if await ok_btn.count():
            await ok_btn.click()
            print("[CV Solver] Klik tombol OK konfirmasi.")
            await asyncio.sleep(1)
            return True

    return False
