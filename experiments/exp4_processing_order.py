"""Exp 4 - Processing order.  Compare four stage orders x two illumination methods x two
contrast methods on development images with COMBINED degradations, then freeze the
best configuration to config/frozen_pipeline.json (used by Exp 5 and the GUI)."""
import copy
import itertools
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, ids, load_clean, load_degraded, load_real, log, mean_by, save_fig, show, write_table
from dip.metrics import full_reference
from dip.pipeline import DEFAULT_CONFIG, run_gray

COMBOS = ["combo_lowlight_noise", "combo_uneven_sp", "combo_uneven_noise_blur"]
ORDERS = {
    "O1 denoise>illum>contrast": ["denoise", "illumination", "contrast"],
    "O2 illum>contrast>denoise": ["illumination", "contrast", "denoise"],
    "O3 illum>denoise>contrast": ["illumination", "denoise", "contrast"],
    "O4 denoise>illum>contrast>sharpen": ["denoise", "illumination", "contrast", "sharpen"],
}
ILLUM = {
    "auto_gamma": {"method": "auto_gamma"},
    "homomorphic": {"method": "homomorphic", "d0": 3, "gamma_l": 0.6, "gamma_h": 1.0, "c": 1.0},
}
CONTRAST = {
    "clahe1.5": {"method": "clahe", "clip_limit": 1.5, "tiles": 8},
    "stretch": {"method": "stretch", "low_pct": 1.0, "high_pct": 99.0},
}


def make_config(order, illum, contrast):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["order"] = ORDERS[order]
    cfg["denoise"].update({"method": "auto"})
    cfg["illumination"].update(ILLUM[illum])
    cfg["contrast"].update(CONTRAST[contrast])
    cfg["sharpen"].update({"method": "unsharp", "sigma": 1.0, "amount": 0.5})
    return cfg


def run():
    rows = []
    dev = ids("reference", "dev")
    for sid in dev:
        clean = load_clean(sid)
        for deg in COMBOS:
            g = load_degraded(sid, deg)
            rows.append({"order": "input (no processing)", "illumination": "-", "contrast": "-",
                         "degradation": deg, "image": sid, **full_reference(clean, g), "s": 0.0})
            for o, il, ct in itertools.product(ORDERS, ILLUM, CONTRAST):
                out, _, info = run_gray(g, make_config(o, il, ct))
                rows.append({"order": o, "illumination": il, "contrast": ct, "degradation": deg,
                             "image": sid, **full_reference(clean, out), "s": info["total_time"]})
    per_deg = mean_by(rows, ["order", "illumination", "contrast", "degradation"], ["PSNR", "SSIM", "s"])
    overall = mean_by(rows, ["order", "illumination", "contrast"], ["PSNR", "SSIM", "s"])
    overall.sort(key=lambda r: -r["SSIM"])
    write_table("exp4_order_overall", overall)
    write_table("exp4_order_per_degradation", per_deg)

    # paired comparison of the two best orders (same image, same degradation)
    top = [r for r in overall if not r["order"].startswith("input")][:2]
    key = lambda r: (r["image"], r["degradation"])  # noqa: E731
    a = {key(r): r["SSIM"] for r in rows if (r["order"], r["illumination"], r["contrast"]) ==
         (top[0]["order"], top[0]["illumination"], top[0]["contrast"])}
    b = {key(r): r["SSIM"] for r in rows if (r["order"], r["illumination"], r["contrast"]) ==
         (top[1]["order"], top[1]["illumination"], top[1]["contrast"])}
    diffs = np.array([a[k] - b[k] for k in a])
    log("exp4", step="paired top-2", first=top[0]["order"], second=top[1]["order"],
        first_wins=int((diffs > 0).sum()), second_wins=int((diffs < 0).sum()),
        mean_diff=float(diffs.mean()), std_diff=float(diffs.std()))
    return overall, per_deg


def freeze(overall):
    best = next(r for r in overall if r["order"] != "input (no processing)")
    cfg = make_config(best["order"], best["illumination"], best["contrast"])
    cfg["_selected_by"] = ("Exp 4: highest mean SSIM over 14 dev references x 3 combined "
                           "degradations; see results/tables/exp4_order_overall.md")
    os.makedirs(os.path.join(ROOT, "config"), exist_ok=True)
    with open(os.path.join(ROOT, "config", "frozen_pipeline.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    log("exp4", frozen_order=best["order"], illumination=best["illumination"],
        contrast=best["contrast"], SSIM=best["SSIM"], PSNR=best["PSNR"])
    return best


def plot(per_deg, best):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    il, ct = best["illumination"], best["contrast"]
    for a, deg in zip(ax, COMBOS):
        rr = [r for r in per_deg if r["degradation"] == deg and
              (r["order"].startswith("input") or (r["illumination"] == il and r["contrast"] == ct))]
        a.barh([r["order"] for r in rr], [r["SSIM"] for r in rr],
               color=["#8c8c8c" if r["order"].startswith("input") else "#3b6ea8" for r in rr])
        for i, r in enumerate(rr):
            a.text(r["SSIM"] + 0.005, i, f"{r['SSIM']:.3f} / {r['PSNR']:.1f} dB", va="center", fontsize=7)
        a.set_title(deg)
        a.set_xlim(0, 1.05)
        a.set_xlabel("mean SSIM")
    fig.suptitle(f"Exp 4: processing orders (illumination={il}, contrast={ct}); labels: SSIM / PSNR")
    save_fig(fig, "exp4_orders.png")

    sid = "U03"
    clean = load_clean(sid)
    g = load_degraded(sid, "combo_uneven_sp")
    fig, axs = plt.subplots(1, 6, figsize=(17, 4))
    show(axs[0], clean, "clean")
    show(axs[1], g, "uneven + salt&pepper")
    for a, o in zip(axs[2:], ORDERS):
        out, _, _ = run_gray(g, make_config(o, il, ct))
        r = full_reference(clean, out)
        show(a, out, f"{o}\n{r['PSNR']:.1f} dB / {r['SSIM']:.3f}")
    fig.suptitle("Order matters: enhancing before removing impulses spreads and amplifies them")
    save_fig(fig, "exp4_order_visual.png")


if __name__ == "__main__":
    overall, per_deg = run()
    best = freeze(overall)
    plot(per_deg, best)
