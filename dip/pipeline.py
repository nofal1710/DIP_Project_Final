"""Configurable enhancement / restoration pipeline.

Each stage works on an 8-bit grayscale (luminance) image.  Colour images are
converted to YCrCb, only Y is processed, and Cr/Cb are put back unchanged, so the
hue is not altered by contrast operations.

FROZEN_CONFIG is the final pipeline selected in Experiment 4 on the development
images; it is what the GUI loads by default and what Experiment 5 evaluates.
"""
import copy
import json
import os
import time

import cv2
import numpy as np

from . import frequency as fq
from . import intensity as it
from . import spatial as sp
from .metrics import estimate_noise_sigma, impulse_fraction

DEFAULT_ORDER = ["denoise", "illumination", "contrast", "sharpen"]

DEFAULT_CONFIG = {
    "order": list(DEFAULT_ORDER),
    "boundary": "reflect",
    "denoise": {"method": "auto", "size": 3, "sigma": 1.0, "d0": 60},
    "illumination": {"method": "homomorphic", "gamma": 0.6, "d0": 30,
                     "gamma_l": 0.6, "gamma_h": 1.4, "c": 1.0},
    "contrast": {"method": "clahe", "clip_limit": 2.0, "tiles": 8,
                 "low_pct": 1.0, "high_pct": 99.0},
    "sharpen": {"method": "none", "sigma": 1.0, "amount": 0.5, "d0": 40},
}

FROZEN_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "config", "frozen_pipeline.json")


def load_frozen():
    """Configuration frozen by Experiment 4 (config/frozen_pipeline.json)."""
    if os.path.exists(FROZEN_PATH):
        with open(FROZEN_PATH) as f:
            cfg = json.load(f)
        cfg.pop("_selected_by", None)
        return cfg
    return copy.deepcopy(DEFAULT_CONFIG)


FROZEN_CONFIG = load_frozen()


def _u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- stages
def stage_denoise(img, p, boundary, log):
    m = p["method"]
    if m == "auto":
        imp = impulse_fraction(img)
        if imp > 0.005:                       # salt & pepper present -> median
            size = 5 if imp > 0.08 else 3
            log.append(f"auto-denoise: impulse fraction {imp:.3f} -> median {size}x{size}")
            return _u8(sp.median_filter(img, size, boundary))
        sigma_n = estimate_noise_sigma(img)
        if sigma_n > 4.0:                     # visible Gaussian-like noise -> Gaussian LPF
            s = float(np.clip(sigma_n / 10.0, 0.7, 2.0))
            log.append(f"auto-denoise: noise sigma {sigma_n:.1f} -> Gaussian sigma {s:.2f}")
            return _u8(sp.gaussian_filter(img, s, boundary=boundary))
        log.append(f"auto-denoise: noise sigma {sigma_n:.1f} -> no denoising")
        return img
    if m == "none":
        return img
    if m == "mean":
        return _u8(sp.mean_filter(img, p["size"], boundary))
    if m == "median":
        return _u8(sp.median_filter(img, p["size"], boundary))
    if m == "gaussian":
        return _u8(sp.gaussian_filter(img, p["sigma"], boundary=boundary))
    if m == "freq_gaussian":
        return _u8(fq.freq_lowpass(img, "gaussian", p["d0"]))
    if m == "freq_ideal":
        return _u8(fq.freq_lowpass(img, "ideal", p["d0"]))
    if m == "freq_butterworth":
        return _u8(fq.freq_lowpass(img, "butterworth", p["d0"], 2))
    raise ValueError(m)


def stage_illumination(img, p, boundary, log):
    m = p["method"]
    if m == "none":
        return img
    if m == "gamma":
        return it.gamma_correct(img, p["gamma"])
    if m == "auto_gamma":
        out, g = it.auto_gamma(img)
        log.append(f"auto-gamma: mean {img.mean():.1f} -> gamma {g:.2f}")
        return out
    if m == "log":
        return it.log_transform(img)
    if m == "homomorphic":
        return _u8(fq.homomorphic_filter(img, p["d0"], p["gamma_l"], p["gamma_h"], p["c"]))
    raise ValueError(m)


def stage_contrast(img, p, boundary, log):
    m = p["method"]
    if m == "none":
        return img
    if m == "stretch":
        return it.contrast_stretch(img, p["low_pct"], p["high_pct"])
    if m == "he":
        return it.hist_equalize(img)
    if m == "clahe":
        return it.clahe(img, p["clip_limit"], p["tiles"])
    raise ValueError(m)


def stage_sharpen(img, p, boundary, log):
    m = p["method"]
    if m == "none":
        return img
    if m == "unsharp":
        return _u8(sp.unsharp_mask(img, p["sigma"], p["amount"], boundary))
    if m == "laplacian":
        return _u8(sp.laplacian_sharpen(img, p["amount"], 8, boundary))
    if m == "hfe":
        return _u8(fq.high_frequency_emphasis(img, p["d0"], 1.0, p["amount"]))
    raise ValueError(m)


STAGES = {"denoise": stage_denoise, "illumination": stage_illumination,
          "contrast": stage_contrast, "sharpen": stage_sharpen}


# --------------------------------------------------------------------------- runner
def run_gray(img, config=None):
    """Run the pipeline on a uint8 grayscale image.
    Returns (result, intermediates[list of (name, image)], info dict)."""
    cfg = copy.deepcopy(config or FROZEN_CONFIG)
    boundary = cfg.get("boundary", "reflect")
    log, times = [], {}
    inter = [("input", img)]
    cur = img
    for name in cfg["order"]:
        t = time.perf_counter()
        cur = STAGES[name](cur, cfg[name], boundary, log)
        times[name] = time.perf_counter() - t
        inter.append((f"{len(inter)}_{name}", cur))
    return cur, inter, {"log": log, "times": times, "total_time": sum(times.values())}


def run(img, config=None):
    """Accepts grayscale or BGR uint8.  For colour, processes the Y channel only."""
    if img.ndim == 2:
        return run_gray(img, config)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y_out, inter_y, info = run_gray(ycc[..., 0], config)

    def merge(y):
        z = ycc.copy()
        z[..., 0] = y
        return cv2.cvtColor(z, cv2.COLOR_YCrCb2BGR)

    inter = [(n, merge(y)) for n, y in inter_y]
    return merge(y_out), inter, info
