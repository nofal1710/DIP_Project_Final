"""Verify the from-scratch NumPy implementations against OpenCV.

Run:  python -m pytest -q tests      (or)   python tests/test_scratch_vs_opencv.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dip import spatial as sp                       # noqa: E402
from dip.histogram import equalize_hist, histogram  # noqa: E402
from dip.metrics import psnr, mse                   # noqa: E402

RNG = np.random.default_rng(0)
IMG = RNG.integers(0, 256, (61, 73)).astype(np.uint8)
CV_BORDER = {"zero": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE,
             "reflect": cv2.BORDER_REFLECT_101, "symmetric": cv2.BORDER_REFLECT,
             "wrap": cv2.BORDER_WRAP}


def test_padding_matches_copymakeborder():
    for mode, flag in CV_BORDER.items():
        ours = sp.pad_image(IMG, 3, 4, mode)
        ref = cv2.copyMakeBorder(IMG, 3, 3, 4, 4, flag, value=0)
        assert np.array_equal(ours, ref), mode


def test_histogram():
    ref = cv2.calcHist([IMG], [0], None, [256], [0, 256]).ravel()
    assert np.array_equal(histogram(IMG), ref.astype(np.int64))


def test_equalize_matches_opencv():
    for seed in range(5):
        img = np.clip(np.random.default_rng(seed).normal(90, 20, (100, 120)), 0, 255).astype(np.uint8)
        ours, _ = equalize_hist(img)
        assert np.array_equal(ours, cv2.equalizeHist(img))


def test_convolution_matches_filter2d():
    k = RNG.normal(size=(5, 3))
    for mode in ("zero", "replicate", "reflect", "symmetric"):   # filter2D has no WRAP
        ours = sp.convolve2d(IMG, k, mode, correlate=True)
        ref = cv2.filter2D(IMG.astype(np.float64), -1, k, borderType=CV_BORDER[mode])
        assert np.allclose(ours, ref, atol=1e-8), mode
    # true convolution = correlation with the kernel rotated by 180 degrees
    ours = sp.convolve2d(IMG, k, "reflect")
    ref = cv2.filter2D(IMG.astype(np.float64), -1, k[::-1, ::-1])
    assert np.allclose(ours, ref, atol=1e-8)


def test_fast_equals_naive_loop():
    k = sp.gaussian_kernel(1.0)
    small = IMG[:15, :17]
    assert np.allclose(sp.convolve2d(small, k), sp.convolve2d_naive(small, k))


def test_mean_gaussian_median_vs_opencv():
    f = IMG.astype(np.float64)
    assert np.allclose(sp.mean_filter(IMG, 5), cv2.blur(f, (5, 5)), atol=1e-8)
    g_cv = cv2.GaussianBlur(f, (7, 7), 1.0, borderType=cv2.BORDER_REFLECT_101)
    assert np.allclose(sp.gaussian_filter(IMG, 1.0, 7), g_cv, atol=1e-6)
    # cv2.medianBlur uses replicate borders
    assert np.array_equal(sp.median_filter(IMG, 5, "replicate").astype(np.uint8), cv2.medianBlur(IMG, 5))


def test_psnr():
    b = np.clip(IMG.astype(int) + 5, 0, 255).astype(np.uint8)
    assert abs(psnr(IMG, b) - cv2.PSNR(IMG, b)) < 1e-9
    assert mse(IMG, IMG) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
