"""Exp 5 - Evaluate the FROZEN pipeline (config/frozen_pipeline.json) on the 10 held-out
test images.  Synthetic test cases (clean reference exists): PSNR/SSIM before vs after.
Real test images (no reference): documented no-reference criteria, never invented
reference scores.  Also: runtime and failure cases."""
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import OUT, ROOT, ids, load_clean, load_degraded, log, mean_by, save_fig, show, write_table
from dip.degrade import DEGRADATIONS
from dip.metrics import full_reference, no_reference
from dip.pipeline import load_frozen, run, run_gray

CFG = load_frozen()

# Documented visual criteria for real images (thresholds fixed BEFORE looking at test results)
CRITERIA = {
    "C1 shadows lifted": "mean brightness of the darkest 25% of pixels increases by >= 10 grey levels",
    "C2 highlights kept": "share of clipped bright pixels (>=250) increases by < 2 percentage points",
    "C3 noise controlled": "estimated noise sigma after <= 1.5 x before",
    "C4 contrast improved": "RMS contrast after >= RMS contrast before",
    "C5 no visible artefacts": "visual inspection: no halos, banding or colour shift (team judgement)",
}


def synthetic():
    rows = []
    for sid in ids("reference", "test"):
        clean = load_clean(sid)
        for deg in DEGRADATIONS:
            g = load_degraded(sid, deg)
            t = time.perf_counter()
            out, _, _ = run_gray(g, CFG)
            dt = time.perf_counter() - t
            a, b = full_reference(clean, g), full_reference(clean, out)
            rows.append({"image": sid, "degradation": deg, "PSNR_in": a["PSNR"], "PSNR_out": b["PSNR"],
                         "SSIM_in": a["SSIM"], "SSIM_out": b["SSIM"], "dSSIM": b["SSIM"] - a["SSIM"],
                         "time_s": dt})
    write_table("exp5_test_synthetic_all", rows)
    summary = mean_by(rows, ["degradation"], ["PSNR_in", "PSNR_out", "SSIM_in", "SSIM_out", "dSSIM", "time_s"])
    write_table("exp5_test_synthetic_summary", summary)
    combos = [r for r in rows if r["degradation"].startswith("combo")]
    log("exp5", step="synthetic test", cases=len(rows),
        combo_SSIM_in=float(np.mean([r["SSIM_in"] for r in combos])),
        combo_SSIM_out=float(np.mean([r["SSIM_out"] for r in combos])),
        combo_PSNR_in=float(np.mean([r["PSNR_in"] for r in combos])),
        combo_PSNR_out=float(np.mean([r["PSNR_out"] for r in combos])),
        worse_cases=sum(r["dSSIM"] < 0 for r in rows))
    return rows


def real():
    rows, crit_rows = [], []
    test_real = ids("real", "test")
    fig, ax = plt.subplots(2, len(test_real), figsize=(4 * len(test_real), 8))
    for j, sid in enumerate(test_real):
        src = cv2.imread(os.path.join(ROOT, "data", "sources", f"{sid}.png"))
        t = time.perf_counter()
        out, inter, info = run(src, CFG)
        dt = time.perf_counter() - t
        d = os.path.join(OUT, "exp5", sid)
        os.makedirs(d, exist_ok=True)
        for name, im in inter:
            cv2.imwrite(os.path.join(d, f"{name}.png"), im)
        cv2.imwrite(os.path.join(d, "final.png"), out)
        gi = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        go = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        a, b = no_reference(gi), no_reference(go)
        q_in, q_out = np.sort(gi.ravel()), np.sort(go.ravel())
        n25 = len(q_in) // 4
        dark_in, dark_out = float(q_in[:n25].mean()), float(q_out[:n25].mean())
        rows.append({"image": sid, "time_s": dt, **{f"{k}_in": v for k, v in a.items()},
                     **{f"{k}_out": v for k, v in b.items()}, "dark25_in": dark_in, "dark25_out": dark_out,
                     "auto_log": " | ".join(info["log"])})
        crit_rows.append({
            "image": sid,
            "C1": "pass" if dark_out - dark_in >= 10 else "fail",
            "C2": "pass" if b["clipped_bright_%"] - a["clipped_bright_%"] < 2 else "fail",
            "C3": "pass" if b["noise_sigma"] <= 1.5 * a["noise_sigma"] else "fail",
            "C4": "pass" if b["rms_contrast"] >= a["rms_contrast"] else "fail",
            "C5": "see report",
            "values": (f"dark25 {dark_in:.0f}->{dark_out:.0f}; clipped {a['clipped_bright_%']:.1f}->"
                       f"{b['clipped_bright_%']:.1f}%; noise {a['noise_sigma']:.1f}->{b['noise_sigma']:.1f}; "
                       f"rms {a['rms_contrast']:.1f}->{b['rms_contrast']:.1f}"),
        })
        ax[0, j].imshow(cv2.cvtColor(src, cv2.COLOR_BGR2RGB)); ax[0, j].set_axis_off(); ax[0, j].set_title(f"{sid} input")
        ax[1, j].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); ax[1, j].set_axis_off()
        ax[1, j].set_title(f"frozen pipeline ({dt * 1000:.0f} ms)")
    fig.suptitle("Exp 5: held-out real images (no clean reference) - frozen pipeline on the Y channel")
    save_fig(fig, "exp5_real_test.png")
    write_table("exp5_test_real_noref", rows)
    write_table("exp5_test_real_criteria", crit_rows)
    write_table("exp5_criteria_definitions", [{"criterion": k, "definition": v} for k, v in CRITERIA.items()])
    log("exp5", step="real test", images=len(rows), mean_time_s=float(np.mean([r["time_s"] for r in rows])),
        criteria={r["image"]: {k: r[k] for k in ("C1", "C2", "C3", "C4")} for r in crit_rows})


def synthetic_figure(rows):
    """Best and worst synthetic test cases (by SSIM change)."""
    rs = sorted(rows, key=lambda r: r["dSSIM"])
    picks = [("worst", rs[0]), ("2nd worst", rs[1]), ("median", rs[len(rs) // 2]), ("best", rs[-1])]
    fig, ax = plt.subplots(len(picks), 3, figsize=(10, 3.1 * len(picks)))
    for i, (lab, r) in enumerate(picks):
        clean = load_clean(r["image"])
        g = load_degraded(r["image"], r["degradation"])
        out, _, _ = run_gray(g, CFG)
        show(ax[i, 0], clean, f"{lab}: {r['image']} clean")
        show(ax[i, 1], g, f"{r['degradation']}\n{r['PSNR_in']:.1f} dB / {r['SSIM_in']:.3f}")
        show(ax[i, 2], out, f"output\n{r['PSNR_out']:.1f} dB / {r['SSIM_out']:.3f}")
    save_fig(fig, "exp5_synthetic_cases.png")

    # bar chart before/after per degradation
    summ = mean_by(rows, ["degradation"], ["SSIM_in", "SSIM_out", "PSNR_in", "PSNR_out"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    x = np.arange(len(summ))
    for a, m in zip(ax, ["SSIM", "PSNR"]):
        a.bar(x - 0.2, [s[f"{m}_in"] for s in summ], 0.4, label="degraded input", color="#8c8c8c")
        a.bar(x + 0.2, [s[f"{m}_out"] for s in summ], 0.4, label="frozen pipeline", color="#3b6ea8")
        a.set_xticks(x)
        a.set_xticklabels([s["degradation"] for s in summ], rotation=35, ha="right")
        a.set_title(f"mean {m} on 6 held-out references")
    ax[0].legend(fontsize=7)
    save_fig(fig, "exp5_synthetic_bars.png")


if __name__ == "__main__":
    rows = synthetic()
    synthetic_figure(rows)
    real()
