"""Exp 10 - Adaptive pipeline (v2): processing order, ablation study, clean-image
preservation, and freezing of the final configuration.  DEVELOPMENT images only.

Cases: every dev reference (14) x (clean + 14 degradations) = 210 images.
Orders compared (same detector, same stage parameters; only the order changes):
  A  impulse > denoise > deblur > illumination > contrast   (restore, then enhance)
  B  impulse > illumination > contrast > denoise > deblur   (enhance, then restore)
  C  impulse > deblur > denoise > illumination > contrast   (deblur before denoise)
  D  illumination > contrast > impulse > denoise > deblur   (enhance first, impulses last)
Ablation: the chosen order with one stage switched off at a time.
The v1 frozen pipeline is run on the same cases for reference."""
import copy
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, ids, load_clean, load_degraded, log, mean_by, save_fig, write_table
from dip import pipeline as v1
from dip.adaptive import load_v2, run_gray, save_v2
from dip.degrade import DEGRADATIONS
from dip.metrics import full_reference

ORDERS = {
    "A restore>enhance": ["impulse", "denoise", "deblur", "illumination", "contrast"],
    "B enhance>restore": ["impulse", "illumination", "contrast", "denoise", "deblur"],
    "C deblur>denoise": ["impulse", "deblur", "denoise", "illumination", "contrast"],
    "D enhance>impulse": ["illumination", "contrast", "impulse", "denoise", "deblur"],
}
CASES = ["clean"] + list(DEGRADATIONS)


def cases():
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        for d in CASES:
            yield sid, d, clean, clean if d == "clean" else load_degraded(sid, d)


def orders():
    base = load_v2()
    rows = []
    for sid, d, clean, g in cases():
        rows.append({"config": "input", "degradation": d, "image": sid, **full_reference(clean, g), "s": 0.0})
        out, _, info = v1.run_gray(g, v1.load_frozen())
        rows.append({"config": "v1 (frozen)", "degradation": d, "image": sid, **full_reference(clean, out),
                     "s": info["total_time"]})
        for name, order in ORDERS.items():
            cfg = copy.deepcopy(base)
            cfg["order"] = order
            out, _, info = run_gray(g, cfg)
            rows.append({"config": name, "degradation": d, "image": sid, **full_reference(clean, out),
                         "s": info["total_time"]})
    for r in rows:
        r["PSNR"] = min(r["PSNR"], 60.0)          # clean & untouched -> inf; capped for averaging
    per = mean_by(rows, ["config", "degradation"], ["PSNR", "SSIM", "s"])
    overall = mean_by(rows, ["config"], ["PSNR", "SSIM", "s"])
    write_table("exp10_orders_per_degradation", per)
    write_table("exp10_orders_overall", overall)
    cand = [r for r in overall if r["config"] in ORDERS]
    best = max(cand, key=lambda r: r["SSIM"])["config"]
    log("exp10", step="orders", overall=[(r["config"], round(r["SSIM"], 4), round(r["PSNR"], 2)) for r in overall],
        chosen=best)
    return best, per, rows


def ablation(order):
    cfg = load_v2()
    cfg["order"] = ORDERS[order]
    rows = []
    variants = [("full v2", ())] + [(f"without {s}", (s,)) for s in ORDERS[order]]
    for sid, d, clean, g in cases():
        if d == "clean":
            continue
        for name, dis in variants:
            out, _, _ = run_gray(g, cfg, disable=dis)
            r = full_reference(clean, out)
            rows.append({"variant": name, "degradation": d, "image": sid, "PSNR": min(r["PSNR"], 60), "SSIM": r["SSIM"]})
    per = mean_by(rows, ["variant", "degradation"], ["PSNR", "SSIM"])
    overall = mean_by(rows, ["variant"], ["PSNR", "SSIM"])
    full = next(r for r in overall if r["variant"] == "full v2")
    for r in overall:
        r["dSSIM vs full"] = r["SSIM"] - full["SSIM"]
        r["dPSNR vs full"] = r["PSNR"] - full["PSNR"]
    write_table("exp10_ablation_overall", overall)
    write_table("exp10_ablation_per_degradation", per)
    log("exp10", step="ablation", rows=[(r["variant"], round(r["dSSIM vs full"], 4)) for r in overall])
    return per


def freeze(order):
    cfg = load_v2()
    cfg["order"] = ORDERS[order]
    cfg["frozen"] = True
    cfg["_selected_by"] = (f"Exp 10: order '{order}' had the highest mean SSIM over 14 dev references x "
                           "(clean + 14 degradations); all parameters fitted on dev in Exp 6-9. "
                           "Frozen before any test image was processed.")
    save_v2(cfg)
    with open(os.path.join(ROOT, "config", "pipeline_v2.json")) as f:
        frozen = json.load(f)
    log("exp10", step="frozen", order=frozen["order"])


def figures(per, best):
    degs = CASES
    fig, ax = plt.subplots(figsize=(15, 4))
    x = np.arange(len(degs))
    cfgs = ["input", "v1 (frozen)", best]
    cols = ["#9aa7b8", "#c0504d", "#3b6ea8"]
    for i, (c, col) in enumerate(zip(cfgs, cols)):
        v = [next(r["SSIM"] for r in per if r["config"] == c and r["degradation"] == d) for d in degs]
        ax.bar(x + (i - 1) * 0.27, v, 0.27, label=c if c != best else f"v2 ({best})", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(degs, rotation=35, ha="right")
    ax.set_ylabel("mean SSIM (dev)")
    ax.legend(fontsize=8)
    ax.set_title("Exp 10: development images - input vs v1 vs adaptive v2, per degradation")
    save_fig(fig, "exp10_v1_vs_v2_dev.png")


if __name__ == "__main__":
    best, per, rows = orders()
    ablation(best)
    freeze(best)
    figures(per, best)
