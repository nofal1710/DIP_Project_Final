"""Exp 2 - Mean vs median vs Gaussian smoothing at several kernel sizes for Gaussian and
salt-and-pepper noise: noise removal (PSNR/SSIM) vs edge preservation.
All filters are the from-scratch implementations in dip/spatial.py."""
import time

import matplotlib.pyplot as plt
import numpy as np

from common import ids, load_clean, load_degraded, log, mean_by, save_fig, show, write_table
from dip import spatial as sp
from dip.metrics import edge_preservation, full_reference

SIZES = [3, 5, 7, 9, 11]
NOISES = ["gauss15", "gauss30", "sp05", "sp15"]


def gauss_sigma_for(k):
    """sigma tied to kernel size (same rule as OpenCV when sigma=0)."""
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8


FILTERS = {
    "mean": lambda f, k: sp.mean_filter(f, k),
    "median": lambda f, k: sp.median_filter(f, k),
    "gaussian": lambda f, k: sp.gaussian_filter(f, gauss_sigma_for(k), size=k),
}


def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def run():
    rows = []
    dev = ids("reference", "dev")
    for sid in dev:
        clean = load_clean(sid)
        for noise in NOISES:
            g = load_degraded(sid, noise)
            base = full_reference(clean, g)
            rows.append({"noise": noise, "filter": "none", "k": 0, "image": sid, **base,
                         "EPI": edge_preservation(clean, g), "ms": 0.0})
            for name, fn in FILTERS.items():
                for k in SIZES:
                    t = time.perf_counter()
                    out = u8(fn(g, k))
                    ms = 1000 * (time.perf_counter() - t)
                    rows.append({"noise": noise, "filter": name, "k": k, "image": sid,
                                 **full_reference(clean, out), "EPI": edge_preservation(clean, out), "ms": ms})
    summary = mean_by(rows, ["noise", "filter", "k"], ["PSNR", "SSIM", "EPI", "ms"])
    write_table("exp2_spatial_summary", summary)
    for noise in NOISES:
        best = max((s for s in summary if s["noise"] == noise), key=lambda s: s["SSIM"])
        log("exp2", noise=noise, best_filter=best["filter"], k=best["k"], SSIM=best["SSIM"],
            PSNR=best["PSNR"], EPI=best["EPI"])
    return summary


def plot(summary):
    fig, ax = plt.subplots(3, 4, figsize=(14, 8.5), sharex=True)
    colors = {"mean": "#3b6ea8", "median": "#c0504d", "gaussian": "#9bbb59"}
    for j, noise in enumerate(NOISES):
        none = next(s for s in summary if s["noise"] == noise and s["filter"] == "none")
        for i, metric in enumerate(["PSNR", "SSIM", "EPI"]):
            a = ax[i, j]
            for f, c in colors.items():
                ss = sorted((s for s in summary if s["noise"] == noise and s["filter"] == f), key=lambda s: s["k"])
                a.plot([s["k"] for s in ss], [s[metric] for s in ss], "o-", color=c, label=f)
            a.axhline(none[metric], color="#888", ls="--", lw=1, label="noisy input")
            if j == 0:
                a.set_ylabel(metric if metric != "EPI" else "edge preservation (EPI)")
            if i == 0:
                a.set_title(noise)
            if i == 2:
                a.set_xlabel("kernel size k")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Exp 2: noise removal (PSNR, SSIM) vs edge preservation (EPI) - mean over dev images")
    save_fig(fig, "exp2_curves.png")


def visual():
    sid = "U05"
    clean = load_clean(sid)
    crop = (slice(60, 220), slice(150, 330))
    fig, ax = plt.subplots(2, 7, figsize=(16, 5.2))
    for i, noise in enumerate(["gauss30", "sp15"]):
        g = load_degraded(sid, noise)
        show(ax[i, 0], clean[crop], "clean" if i == 0 else None)
        show(ax[i, 1], g[crop], noise)
        for j, (name, k) in enumerate([("mean", 3), ("mean", 7), ("median", 3), ("median", 7),
                                       ("gaussian", 7)]):
            out = u8(FILTERS[name](g, k))
            r = full_reference(clean, out)
            show(ax[i, j + 2], out[crop], f"{name} {k}x{k}\n{r['PSNR']:.1f} dB / {r['SSIM']:.3f}")
    fig.suptitle("Exp 2 (crop of U05): median removes impulses and keeps edges; mean/Gaussian smear them")
    save_fig(fig, "exp2_visual.png")


if __name__ == "__main__":
    s = run()
    plot(s)
    visual()
