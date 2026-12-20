"""Point (intensity) transformations s = T(r) for 8-bit images."""
import cv2
import numpy as np

from .histogram import equalize_hist


def to_uint8(img):
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def negative(img):
    return 255 - np.asarray(img, dtype=np.uint8)


def log_transform(img):
    """s = c log(1 + r),  c chosen so that 255 -> 255."""
    c = 255.0 / np.log1p(255.0)
    return to_uint8(c * np.log1p(np.asarray(img, dtype=np.float64)))


def gamma_lut(gamma):
    r = np.arange(256) / 255.0
    return to_uint8(255.0 * r ** gamma)


def gamma_correct(img, gamma):
    """Power-law s = 255 (r/255)^gamma.  gamma<1 brightens dark regions, gamma>1 darkens."""
    return gamma_lut(gamma)[img]


def auto_gamma(img, target_mean=0.5):
    """Pick gamma so that the mean normalised intensity maps to `target_mean`:
    gamma = log(target) / log(mean).  Returns (image, gamma)."""
    m = np.clip(img.mean() / 255.0, 1e-3, 0.999)
    g = float(np.clip(np.log(target_mean) / np.log(m), 0.25, 4.0))
    return gamma_correct(img, g), g


def contrast_stretch(img, low_pct=1.0, high_pct=99.0):
    """Linear min-max stretch using percentiles (robust to a few outliers).
    s = 255 (r - r_lo) / (r_hi - r_lo), clipped."""
    lo, hi = np.percentile(img, [low_pct, high_pct])
    if hi <= lo:
        return img.copy()
    return to_uint8((img.astype(np.float64) - lo) * 255.0 / (hi - lo))


def piecewise_linear(img, r1, s1, r2, s2):
    """Three-segment contrast stretching through (0,0),(r1,s1),(r2,s2),(255,255)."""
    lut = np.interp(np.arange(256), [0, r1, r2, 255], [0, s1, s2, 255])
    return to_uint8(lut)[img]


def clahe(img, clip_limit=2.0, tiles=8):
    """Contrast Limited Adaptive HE (OpenCV implementation, used as a reference method)."""
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(img)


def hist_equalize(img):
    """From-scratch global histogram equalisation (see histogram.py)."""
    return equalize_hist(img)[0]
