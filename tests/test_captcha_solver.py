"""
Unit test untuk modul Computer Vision & YOLO CAPTCHA Solver
"""

import pytest
from src.captcha_solver import OpenCVCaptchaSolver, YoloCaptchaSolver, solve_geetest_with_vision


def test_opencv_solver_initialization():
    try:
        solver = OpenCVCaptchaSolver()
        assert solver is not None
    except RuntimeError:
        pytest.skip("OpenCV tidak terinstall di lingkungan ini")


def test_yolo_solver_initialization():
    try:
        solver = YoloCaptchaSolver(model_path="yolov8n.pt")
        assert solver is not None
    except Exception:
        pytest.skip("Ultralytics atau weights YOLOv8 tidak tersedia")
