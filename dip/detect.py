"""Automatic degradation detection (classical image statistics, no learning model).

analyze(img) measures a small set of interpretable features; detect(img, thresholds)
turns them into yes/no flags with a written reason for each decision.  The thresholds
are single-feature decision stumps fitted on the DEVELOPMENT images only
(experiments/exp6_detection.py) and stored in config/pipeline_v2.json.

Feature               meaning                                              flag(s)
mean, p1..p99         brightness level and robust range                    low_light, overexposure, low_contrast
clipped_bright        share of pixels >= 250 (lost highlights)             overexposure
impulse_fraction      0/255 pixels that disagree with their 3x3 median      salt_pepper
noise_sigma           Immerkaer estimate on the flattest half of the image  gaussian_noise
blur_sigma            re-blur gradient-ratio estimate of Gaussian blur      gaussian_blur
motion_anisotropy     E_min/E_max of directional gradient energy            motion_blur (candidate)
motion_cepstrum_peak  depth of the cepstral minimum (std units)            motion_blur (candidate)
illum_unevenness      spread of a heavily smoothed background estimate     uneven_illumination
"""
import numpy as np

from .restoration import estimate_gaussian_blur, estimate_motion_blur
from .spatial import convolve2d, gaussian_filter, median_filter, sobel_magnitude
from .validation import as_gray_uint8

FLAGS = ["low_light", "overexposure", "low_contrast", "uneven_illumination",
         "gaussian_noise", "salt_pepper", "gaussian_blur", "motion_blur"]

# feature, direction (">" flag when feature > thr), default threshold (replaced by the
# values fitted on the development set, see config/pipeline_v2.json)
DEFAULT_RULES = {
    "low_light": ("mean", "<", 70.0),
    "overexposure": ("p50", ">", 190.0),
    "low_contrast": ("dynamic_range", "<", 120.0),
    "uneven_illumination": ("illum_unevenness", ">", 0.8),
    "gaussian_noise": ("noise_sigma", ">", 6.0),
    "salt_pepper": ("impulse_fraction", ">", 0.005),
    "gaussian_blur": ("blur_sigma", ">", 1.6),
    "motion_blur": ("motion_anisotropy", "<", 0.35),
}


def impulse_mask(img8, med=None):
    """Pixels at 0 or 255 that differ by > 60 from their 3x3 median (likely impulses)."""
    med = median_filter(img8, 3) if med is None else med
    return ((img8 == 0) | (img8 == 255)) & (np.abs(img8.astype(np.float64) - med) > 60)


def estimate_noise_sigma_flat(img, keep=0.5, exclude=None):
    """Immerkaer (1996) noise estimate restricted to the flattest `keep` fraction of
    pixels (lowest Sobel gradient), so edges and texture are not mistaken for noise
    (idea of Tai & Yang, 2008).  sigma = sqrt(pi/2) / 6 * mean|I * N| over those pixels."""
    f = np.asarray(img, dtype=np.float64)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    r = np.abs(convolve2d(f, k, "reflect"))[1:-1, 1:-1]
    g = sobel_magnitude(f)[1:-1, 1:-1]
    if r.size == 0:
        return 0.0
    # pixels at (or next to) 0/255 are clipped: the noise there was cut off, so they
    # would make the estimate too low (found on dev images with white/black areas)
    core = f[1:-1, 1:-1]
    valid = (core > 5) & (core < 250)
    if exclude is not None:                       # e.g. impulse pixels and their 3x3 neighbours
        ex = exclude.copy()
        ex[1:, :] |= exclude[:-1, :]
        ex[:-1, :] |= exclude[1:, :]
        ex[:, 1:] |= ex[:, :-1].copy()
        ex[:, :-1] |= ex[:, 1:].copy()
        valid &= ~ex[1:-1, 1:-1]
    if valid.sum() < 0.05 * valid.size:
        valid = np.ones_like(valid)
    gv = g[valid]
    mask = valid & (g <= np.quantile(gv, keep))
    return float(np.sqrt(np.pi / 2) * r[mask].mean() / 6.0)


def background_illumination(img, cell=16, sigma_cells=2.0):
    """Large-scale illumination estimate: block means on a cell x cell grid, smoothed
    with a Gaussian (sigma in cells), then expanded back to full size (bilinear)."""
    f = np.asarray(img, dtype=np.float64)
    h, w = f.shape
    gh, gw = max(1, h // cell), max(1, w // cell)
    small = f[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell).mean(axis=(1, 3)) if h >= cell and w >= cell else np.full((1, 1), f.mean())
    if min(small.shape) >= 3:
        small = gaussian_filter(small, sigma_cells, boundary="replicate")
    # bilinear upsampling to full size
    yi = np.clip((np.arange(h) + 0.5) / cell - 0.5, 0, small.shape[0] - 1)
    xi = np.clip((np.arange(w) + 0.5) / cell - 0.5, 0, small.shape[1] - 1)
    y0, x0 = np.floor(yi).astype(int), np.floor(xi).astype(int)
    y1, x1 = np.minimum(y0 + 1, small.shape[0] - 1), np.minimum(x0 + 1, small.shape[1] - 1)
    fy, fx = (yi - y0)[:, None], (xi - x0)[None, :]
    top = small[y0][:, x0] * (1 - fx) + small[y0][:, x1] * fx
    bot = small[y1][:, x0] * (1 - fx) + small[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def illumination_trend(img, cell=16):
    """Strength of a SMOOTH global illumination trend: a quadratic surface
    a + bx + cy + dx^2 + exy + fy^2 is least-squares fitted to the log of the block-mean
    background; the result is the 5-95 % spread of that surface (log units, 0.69 = a
    factor of 2).  Objects and texture do not follow a quadratic, so they affect it less
    than a raw max/min of the background."""
    f = np.asarray(img, dtype=np.float64)
    h, w = f.shape
    gh, gw = h // cell, w // cell
    if gh < 3 or gw < 3:
        return 0.0
    small = f[:gh * cell, :gw * cell].reshape(gh, cell, gw, cell).mean(axis=(1, 3))
    y, x = np.mgrid[0:gh, 0:gw]
    x = x.ravel() / max(gw - 1, 1) - 0.5
    y = y.ravel() / max(gh - 1, 1) - 0.5
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    z = np.log1p(small.ravel())
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    surf = A @ coef
    lo, hi = np.percentile(surf, [5, 95])
    return float(hi - lo)


def analyze(img):
    """Measure all features of a grayscale uint8 image.  Returns a dict of floats."""
    f8 = as_gray_uint8(img)
    f = f8.astype(np.float64)
    p1, p5, p50, p95, p99 = np.percentile(f, [1, 5, 50, 95, 99])
    med = median_filter(f8, 3)
    imask = impulse_mask(f8, med)
    imp = float(imask.mean())
    # Noise is measured on the image itself but ignoring impulse pixels.  Blur,
    # direction and illumination are measured on a 3x3-median copy when there are many
    # impulses (> 2 %), so salt & pepper is not mistaken for texture / sharp detail.
    # (Clipped Gaussian noise also creates some 0/255 pixels, up to ~1.5 % on dev.)
    noise = estimate_noise_sigma_flat(f, exclude=imask)
    base = med.astype(np.float64) if imp > 0.02 else f
    bg = background_illumination(base)
    b5, b95 = np.percentile(bg, [5, 95])
    angle, length, aniso, peak = estimate_motion_blur(base)
    return {
        "mean": float(f.mean()), "std": float(f.std()),
        "p1": float(p1), "p5": float(p5), "p50": float(p50), "p95": float(p95), "p99": float(p99),
        "dynamic_range": float(p99 - p1),
        "dark_fraction": float((f8 < 30).mean()),
        "clipped_bright": float((f8 >= 250).mean()),
        "impulse_fraction": float(imp),
        "noise_sigma": noise,
        "blur_sigma": estimate_gaussian_blur(base),
        "motion_angle": angle, "motion_length": length, "motion_anisotropy": aniso, "motion_cepstrum_peak": peak,
        "illum_unevenness": float((b95 - b5) / (b95 + b5 + 1e-6)),
        "illum_trend": illumination_trend(base),
        "background_min": float(b5), "background_max": float(b95),
    }


def detect(img, rules=None, features=None):
    """Return (flags: dict flag->bool, features, reasons: dict flag->text)."""
    rules = rules or DEFAULT_RULES
    feats = features or analyze(img)
    flags, reasons = {}, {}
    for flag in FLAGS:
        feat, op, thr = rules[flag]
        v = feats[feat]
        on = v < thr if op == "<" else v > thr
        flags[flag] = bool(on)
        reasons[flag] = f"{feat} = {v:.3f} {'<' if v < thr else '>='} {thr:.3f} -> {'DETECTED' if on else 'not detected'}"
    # consistency rules (documented, not learned)
    if flags["motion_blur"] and flags["gaussian_blur"]:
        flags["gaussian_blur"] = False
        reasons["gaussian_blur"] += " (overridden: blur is directional -> motion blur)"
    if flags["motion_blur"] and feats["noise_sigma"] > 2 * rules["gaussian_noise"][2]:
        flags["motion_blur"] = False
        reasons["motion_blur"] += " (overridden: strong noise makes the direction estimate unreliable)"
    if flags["low_light"] and flags["overexposure"]:
        flags["overexposure"] = False
    return flags, feats, reasons
