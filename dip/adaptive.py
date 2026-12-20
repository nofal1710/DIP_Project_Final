"""Adaptive enhancement / restoration pipeline (v2).

Difference from v1 (dip/pipeline.py, kept unchanged for comparison):
  v1 applies auto-gamma + CLAHE + automatic denoising to EVERY image.
  v2 first DETECTS which problems the image has (dip/detect.py), runs only the stages
  whose problem was detected, chooses each stage's parameters from measured image
  statistics, and writes down why.  An image with no detected problem is returned
  unchanged (clean-image preservation).

Stages (order configurable, default chosen in Experiment 10):
  impulse      salt & pepper      -> 3x3 median, repeated while impulses remain (max 2)
  denoise      Gaussian noise     -> adaptive local noise filter or Gaussian LPF (sigma from noise)
  deblur       Gaussian / motion  -> Wiener deconvolution with the estimated PSF
  illumination low light / over-exposure -> adaptive gamma;  uneven -> background division
               (or homomorphic / CLAHE, see config)
  contrast     low contrast       -> percentile stretch (or CLAHE)

All numeric choices live in config/pipeline_v2.json and were fitted on the
DEVELOPMENT images only.
"""
import copy
import json
import os
import time

import cv2
import numpy as np

from . import frequency as fq
from . import intensity as it
from . import restoration as rs
from . import spatial as sp
from .detect import DEFAULT_RULES, FLAGS, background_illumination, detect, estimate_noise_sigma_flat, impulse_mask
from .validation import ImageError, as_gray_uint8

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "pipeline_v2.json")

DEFAULT_V2 = {
    "order": ["impulse", "denoise", "deblur", "illumination", "contrast"],
    "detection": {k: list(v) for k, v in DEFAULT_RULES.items()},
    "impulse": {"size": 3, "max_passes": 2},
    "denoise": {"method": "adaptive_local", "window": 7, "noise_scale": 1.0,
                "gauss_a": 0.07, "gauss_min": 0.6, "gauss_max": 2.5},
    "deblur": {"enabled": True, "K_scale": 1.0, "K_min": 0.003, "max_noise": 6.0,
               "motion_length_bias": 1.5, "gauss_sigma_scale": 1.0},
    "illumination": {"low_light_target": 0.45, "night_target": 0.30, "gamma_min": 0.35,
                     "overexposure_target": 0.50, "gamma_max": 2.5,
                     "night_bright_fraction": 0.004, "uneven_method": "background",
                     "background_cell": 16, "background_sigma": 2.0, "background_strength": 1.0,
                     "homomorphic": [3, 0.6, 1.0], "clahe_clip": 1.0},
    "contrast": {"method": "stretch", "low_pct": 1.0, "high_pct": 99.0, "clahe_clip": 1.5},
}


def load_v2(path=CONFIG_PATH):
    cfg = copy.deepcopy(DEFAULT_V2)
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        for k, v in saved.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def save_v2(cfg, path=CONFIG_PATH, note=None):
    out = copy.deepcopy(cfg)
    if note:
        out.setdefault("_notes", []).append(note)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def _u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def rules_of(cfg):
    return {k: tuple(v) for k, v in cfg["detection"].items()}


# --------------------------------------------------------------------------- stages
def stage_impulse(img, flags, feats, cfg, ctx):
    if not flags["salt_pepper"]:
        return img, None
    p = cfg["impulse"]
    out = img
    passes = 0
    for _ in range(int(p["max_passes"])):
        out = _u8(sp.median_filter(out, p["size"]))
        passes += 1
        if impulse_mask(out).mean() < 0.001:
            break
    return out, {"algorithm": f"median {p['size']}x{p['size']} x{passes}",
                 "reason": f"salt & pepper detected (impulse fraction {feats['impulse_fraction']:.3f}); "
                           "median ignores outliers, mean/Gaussian would smear them (Exp 2)"}


def stage_denoise(img, flags, feats, cfg, ctx):
    p = cfg["denoise"]
    sigma = estimate_noise_sigma_flat(img)          # re-measured on the CURRENT image
    thr = cfg["detection"]["gaussian_noise"][2]
    if not flags["gaussian_noise"] or sigma <= thr:
        if flags["gaussian_noise"]:
            return img, {"algorithm": "skipped", "reason": f"noise detected at input but now sigma={sigma:.1f} <= {thr:.1f}"}
        return img, None
    ctx["noise_sigma_before_denoise"] = sigma
    if p["method"] == "adaptive_local":
        out = _u8(sp.adaptive_local_noise_filter(img, sigma * p["noise_scale"], p["window"]))
        alg = f"adaptive local noise filter, window {p['window']}x{p['window']}, sigma_eta={sigma * p['noise_scale']:.1f}"
    elif p["method"] == "gaussian":
        s = float(np.clip(p["gauss_a"] * sigma, p["gauss_min"], p["gauss_max"]))
        out = _u8(sp.gaussian_filter(img, s))
        alg = f"Gaussian filter sigma={s:.2f}"
    else:
        raise ImageError(f"unknown denoise method {p['method']}")
    return out, {"algorithm": alg, "reason": f"estimated noise sigma {sigma:.1f} > threshold {thr:.1f}"}


def stage_deblur(img, flags, feats, cfg, ctx):
    p = cfg["deblur"]
    if not (flags["gaussian_blur"] or flags["motion_blur"]) or not p["enabled"]:
        return img, None
    noise_now = estimate_noise_sigma_flat(img)
    if noise_now > p["max_noise"]:
        return img, {"algorithm": "skipped",
                     "reason": f"blur detected but residual noise sigma {noise_now:.1f} > {p['max_noise']}: "
                               "Wiener would amplify it (Exp 8)"}
    if flags["motion_blur"]:
        L = max(feats["motion_length"] + p["motion_length_bias"], 2.0)
        psf = rs.motion_psf(L, feats["motion_angle"])
        desc = f"motion PSF length {L:.1f}px angle {feats['motion_angle']:.0f} deg"
    else:
        s = max(feats["blur_sigma"] * p["gauss_sigma_scale"], 0.3)
        psf = rs.gaussian_psf(s)
        desc = f"Gaussian PSF sigma {s:.2f}"
    K = rs.wiener_K_from_noise(noise_now, img, p["K_scale"], p["K_min"])
    out = _u8(rs.wiener_deconvolve(img, psf, K))
    ctx["psf"] = psf
    return out, {"algorithm": f"Wiener deconvolution, {desc}, K={K:.4f}",
                 "reason": f"blur detected (sigma est {feats['blur_sigma']:.2f}, anisotropy {feats['motion_anisotropy']:.2f}); "
                           f"K from noise {noise_now:.1f} / signal variance"}


def background_correct(img, cell=16, sigma=2.0, strength=1.0):
    """Flat-field correction with background estimation:

        r = f / (B / mean(B))^strength

    B is a smooth estimate of the illumination (block means + Gaussian, see
    detect.background_illumination).  strength = 1 removes the estimated illumination
    completely; strength < 1 removes it partly, which limits the damage when the
    "illumination" is really a dark object (an unavoidable ambiguity, see Exp 6/9)."""
    f = img.astype(np.float64)
    B = np.maximum(background_illumination(f, cell, sigma), 1.0)
    return f / (B / B.mean()) ** strength


def stage_illumination(img, flags, feats, cfg, ctx):
    p = cfg["illumination"]
    steps, reasons = [], []
    out = img
    if flags["uneven_illumination"]:
        m = p["uneven_method"]
        if m == "background":
            out = _u8(background_correct(out, p["background_cell"], p["background_sigma"], p.get("background_strength", 1.0)))
            steps.append(f"background division (cell {p['background_cell']}, sigma {p['background_sigma']}, "
                         f"strength {p.get('background_strength', 1.0)})")
        elif m == "homomorphic":
            out = _u8(fq.homomorphic_filter(out, *p["homomorphic"]))
            steps.append(f"homomorphic D0={p['homomorphic'][0]}, gL={p['homomorphic'][1]}")
        elif m == "clahe":
            out = it.clahe(out, p["clahe_clip"])
            steps.append(f"CLAHE clip {p['clahe_clip']}")
        reasons.append(f"uneven illumination (trend {feats['illum_trend']:.2f})")
    if flags["low_light"]:
        night = feats["clipped_bright"] > p["night_bright_fraction"]
        target = p["night_target"] if night else p["low_light_target"]
        m = np.clip(out.mean() / 255.0, 1e-3, 0.999)
        g = float(np.clip(np.log(target) / np.log(m), p["gamma_min"], 1.0))
        out = it.gamma_correct(out, g)
        steps.append(f"gamma {g:.2f} (target mean {target:.2f}{', night scene' if night else ''})")
        reasons.append(f"low light (mean {feats['mean']:.0f})" + (
            f"; {100 * feats['clipped_bright']:.2f}% saturated light sources -> night target, scene kept dark" if night else ""))
    elif flags["overexposure"]:
        m = np.clip(out.mean() / 255.0, 1e-3, 0.999)
        g = float(np.clip(np.log(p["overexposure_target"]) / np.log(m), 1.0, p["gamma_max"]))
        out = it.gamma_correct(out, g)
        steps.append(f"gamma {g:.2f} (darken)")
        reasons.append(f"over-exposure (median {feats['p50']:.0f}); clipped highlights ({100 * feats['clipped_bright']:.1f}%) cannot be recovered")
    if not steps:
        return img, None
    return out, {"algorithm": " + ".join(steps), "reason": "; ".join(reasons)}


def stage_contrast(img, flags, feats, cfg, ctx):
    p = cfg["contrast"]
    if not flags["low_contrast"]:
        return img, None
    if p["method"] == "stretch":
        out = it.contrast_stretch(img, p["low_pct"], p["high_pct"])
        alg = f"percentile stretch {p['low_pct']}-{p['high_pct']}%"
    elif p["method"] == "clahe":
        out = it.clahe(img, p["clahe_clip"])
        alg = f"CLAHE clip {p['clahe_clip']}"
    elif p["method"] == "he":
        out = it.hist_equalize(img)
        alg = "histogram equalisation (from scratch)"
    else:
        raise ImageError(p["method"])
    return out, {"algorithm": alg, "reason": f"low contrast (p1-p99 range {feats['dynamic_range']:.0f} grey levels)"}


STAGES = {"impulse": stage_impulse, "denoise": stage_denoise, "deblur": stage_deblur,
          "illumination": stage_illumination, "contrast": stage_contrast}


# --------------------------------------------------------------------------- runner
def run_gray(img, cfg=None, disable=(), flags_override=None):
    """Returns (output, intermediates [(name, img)], info) for a grayscale uint8 image.
    `disable` lists stage names to switch off (used by the ablation study).
    `flags_override` replaces the detector's decisions (diagnostic "oracle" analysis in
    Exp 11 and the manual mode of the GUI); the features are still measured."""
    img = as_gray_uint8(img)
    cfg = cfg or load_v2()
    t0 = time.perf_counter()
    flags, feats, reasons = detect(img, rules_of(cfg))
    if flags_override is not None:
        for f in FLAGS:
            on = bool(flags_override.get(f, False))
            if on != flags[f]:
                reasons[f] += f" -> OVERRIDDEN to {'on' if on else 'off'}"
            flags[f] = on
    t_detect = time.perf_counter() - t0
    inter = [("input", img)]
    decisions, times, ctx = [], {"detect": t_detect}, {}
    cur = img
    for name in cfg["order"]:
        t = time.perf_counter()
        if name in disable:
            new, dec = cur, {"algorithm": "disabled (ablation)", "reason": "switched off for the ablation study"}
        else:
            new, dec = STAGES[name](cur, flags, feats, cfg, ctx)
        times[name] = time.perf_counter() - t
        if dec is None:
            decisions.append({"stage": name, "applied": False, "algorithm": "(not run)",
                              "reason": "no related problem detected"})
        else:
            applied = dec["algorithm"] not in ("skipped", "disabled (ablation)")
            decisions.append({"stage": name, "applied": applied, **dec})
            if applied:
                inter.append((f"{len(inter)}_{name}", new))
        cur = new
    info = {"flags": flags, "features": feats, "detector_reasons": reasons, "decisions": decisions,
            "times": times, "total_time": time.perf_counter() - t0}
    return cur, inter, info


def run(img, cfg=None, disable=(), flags_override=None):
    """Grayscale or BGR colour (Y channel of YCrCb processed, chroma kept)."""
    if img is None:
        raise ImageError("no image")
    if img.ndim == 2:
        return run_gray(img, cfg, disable, flags_override)
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ImageError(f"unsupported image shape {img.shape}")
    if img.shape[2] == 4:
        img = img[..., :3]
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y_out, inter_y, info = run_gray(ycc[..., 0], cfg, disable, flags_override)

    def merge(y):
        z = ycc.copy()
        z[..., 0] = y
        return cv2.cvtColor(z, cv2.COLOR_YCrCb2BGR)

    return merge(y_out), [(n, merge(y)) for n, y in inter_y], info


def decision_report(info):
    """Human-readable log of detections and decisions (GUI / CLI / saved outputs)."""
    lines = ["DETECTION"]
    for f in FLAGS:
        lines.append(f"  [{'x' if info['flags'][f] else ' '}] {f:20s} {info['detector_reasons'][f]}")
    lines.append("DECISIONS")
    for d in info["decisions"]:
        lines.append(f"  {d['stage']:12s} {'APPLIED' if d['applied'] else 'skipped'}: {d['algorithm']}  | {d['reason']}")
    lines.append(f"total time {1000 * info['total_time']:.0f} ms")
    return "\n".join(lines)
