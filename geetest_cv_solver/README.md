# Standalone GeeTest v4 Icon CAPTCHA Solver (Pure OpenCV + Playwright)

Modul independen (*standalone*) untuk menyelesaikan CAPTCHA GeeTest v4 berbasis **Icon / Shape Matching** tanpa ketergantungan pada *machine learning* berat (YOLO / ONNX / ddddocr) atau *network intercept*.

## 🚀 Fitur Utama
1. **Zero Heavy ML**: Menggunakan murni algoritma Computer Vision dari `OpenCV` (`cv2`).
2. **Rotation-Invariant IoU Matching**: Mampu mencocokkan ikon yang terputar hingga 45° - 315°.
3. **DOM Header Prompt Extractor**: Mengambil file PNG ikon petunjuk langsung dari elemen `<img>` DOM header Playwright untuk akurasi 100%.
4. **Adaptive Thresholding**: Mengisolasi gambar garis putih (*white container badges*) pada foto latar belakang.

---

## 📁 Struktur Folder
```text
geetest_cv_solver/
├── __init__.py           # Export modul
├── vision.py             # Logika OpenCV (Thresholding, Masking, Rotasi, Matching IoU)
├── playwright_solver.py  # Integrasi Playwright (Interaksi mouse & DOM)
├── example.py            # Contoh script penggunaan langsung
└── README.md             # Dokumentasi
```

---

## 🛠️ Cara Penggunaan di Project Lain

Cukup copy folder `geetest_cv_solver` ke root project kamu, lalu panggil fungsi `solve_geetest_cv_playwright(page)`:

```python
import asyncio
from playwright.async_api import async_playwright
from geetest_cv_solver import solve_geetest_cv_playwright

async def run():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()

        await page.goto("https://target-website.com/login")
        
        # Trigger Captcha ...
        await page.click("#login-button")

        # Panggil solver CV
        success = await solve_geetest_cv_playwright(page, timeout_seconds=30)
        
        if success:
            print("CAPTCHA Berhasil Diselesaikan!")
```

---

## 🔧 Dependensi
Pastikan library berikut sudah terinstall di virtual environment kamu:
* `opencv-python`
* `numpy`
* `playwright`
* `requests`
