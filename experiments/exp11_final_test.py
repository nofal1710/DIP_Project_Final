"""Exp 11 - Final evaluation on the HELD-OUT test images: v1 (frozen in Exp 4) vs the
adaptive v2 (frozen in Exp 10).  This script is run once, after both were frozen; it
changes no parameter.

Synthetic test cases: 6 test references x 14 degradations (+ the 6 clean images).
  MSE / PSNR / SSIM before and after, absolute and percentage improvement, mean and
  standard deviation, best / worst / failure cases, runtime.
Detection accuracy of v2 on the test cases (ground truth from the degradation labels).
Real test images (no reference): documented criteria C1-C5 (fixed in v1, before any test
result was seen), for v1 and v2; intermediate outputs and decision logs saved."""
import json
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import OUT, ROOT, ids, load_clean, load_degraded, log, save_fig, show, write_table
from dip import pipeline as v1
from dip.adaptive import FLAGS, decision_report, load_v2, run, run_gray
from dip.degrade import DEGRADATION_LABELS, DEGRADATIONS
from dip.metrics import full_reference, no_reference

CFG1 = v1.load_frozen()
CFG2 = load_v2()
assert CFG2.get("frozen"), "v2 must be frozen by Exp 10 before the final test"
CAP = 60.0   # PSNR of an unchanged clean image is infinite; capped for averaging


def stats(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std())


def synthetic():
    rows, det = [], []
    for sid in ids("reference", "test"):
        clean = load_clean(sid)
        for d in ["clean"] + list(DEGRADATIONS):
            g = clean if d == "clean" else load_degraded(sid, d)
            t = time.perf_counter()
            o1, _, _ = v1.run_gray(g, CFG1)
            t1 = time.perf_counter() - t
            t = time.perf_counter()
            o2, _, info = run_gray(g, CFG2)
            t2 = time.perf_counter() - t
            a, b, c = full_reference(clean, g), full_reference(clean, o1), full_reference(clean, o2)
            truth = set() if d == "clean" else DEGRADATION_LABELS[d]
            flags = {f for f, v in info["flags"].items() if v}
            rows.append({"image": sid, "degradation": d,
                         "MSE_in": a["MSE"], "MSE_v1": b["MSE"], "MSE_v2": c["MSE"],
                         "PSNR_in": min(a["PSNR"], CAP), "PSNR_v1": min(b["PSNR"], CAP), "PSNR_v2": min(c["PSNR"], CAP),
                         "SSIM_in": a["SSIM"], "SSIM_v1": b["SSIM"], "SSIM_v2": c["SSIM"],
                         "time_v1_s": t1, "time_v2_s": t2,
                         "missed": "+".join(sorted(truth - flags)), "false": "+".join(sorted(flags - truth)),
                         "v2_stages": " | ".join(f"{x['stage']}: {x['algorithm']}" for x in info["decisions"] if x["applied"])})
            det.append((truth, flags))
    write_table("exp11_test_all_cases", rows)
    return rows, det


def summaries(rows):
    out = []
    groups = [("clean (no degradation)", [r for r in rows if r["degradation"] == "clean"])]
    groups += [(d, [r for r in rows if r["degradation"] == d]) for d in DEGRADATIONS]
    groups += [("ALL degraded", [r for r in rows if r["degradation"] != "clean"]),
               ("combined degradations", [r for r in rows if r["degradation"].startswith("combo")])]
    for name, rr in groups:
        e = {"group": name, "n": len(rr)}
        for m in ("PSNR", "SSIM"):
            for k in ("in", "v1", "v2"):
                mu, sd = stats([r[f"{m}_{k}"] for r in rr])
                e[f"{m}_{k}"] = f"{mu:.3f} ± {sd:.3f}" if m == "SSIM" else f"{mu:.2f} ± {sd:.2f}"
        dps = [r["PSNR_v2"] - r["PSNR_in"] for r in rr]
        dss = [r["SSIM_v2"] - r["SSIM_in"] for r in rr]
        e["dPSNR v2-in (dB)"] = f"{np.mean(dps):+.2f}"
        e["dSSIM v2-in"] = f"{np.mean(dss):+.3f}"
        base = np.mean([r["SSIM_in"] for r in rr])
        e["SSIM gain %"] = f"{100 * np.mean(dss) / base:+.1f}" if name != "clean (no degradation)" else "-"
        e["dSSIM v2-v1"] = f"{np.mean([r['SSIM_v2'] - r['SSIM_v1'] for r in rr]):+.3f}"
        e["time v2 (s)"] = f"{np.mean([r['time_v2_s'] for r in rr]):.3f}"
        out.append(e)
    write_table("exp11_test_summary", out)
    allr = [r for r in rows if r["degradation"] != "clean"]
    log("exp11", step="synthetic test", cases=len(allr),
        SSIM_in=np.mean([r["SSIM_in"] for r in allr]), SSIM_v1=np.mean([r["SSIM_v1"] for r in allr]),
        SSIM_v2=np.mean([r["SSIM_v2"] for r in allr]), PSNR_in=np.mean([r["PSNR_in"] for r in allr]),
        PSNR_v1=np.mean([r["PSNR_v1"] for r in allr]), PSNR_v2=np.mean([r["PSNR_v2"] for r in allr]),
        v2_worse_SSIM=sum(r["SSIM_v2"] < r["SSIM_in"] for r in allr),
        v1_worse_SSIM=sum(r["SSIM_v1"] < r["SSIM_in"] for r in allr),
        v2_worse_PSNR=sum(r["PSNR_v2"] < r["PSNR_in"] for r in allr),
        v1_worse_PSNR=sum(r["PSNR_v1"] < r["PSNR_in"] for r in allr),
        clean_SSIM_v1=np.mean([r["SSIM_v1"] for r in rows if r["degradation"] == "clean"]),
        clean_SSIM_v2=np.mean([r["SSIM_v2"] for r in rows if r["degradation"] == "clean"]))
    return out


def best_worst(rows):
    allr = [r for r in rows if r["degradation"] != "clean"]
    allr.sort(key=lambda r: r["SSIM_v2"] - r["SSIM_in"])
    keep = ["image", "degradation", "SSIM_in", "SSIM_v1", "SSIM_v2", "PSNR_in", "PSNR_v2", "missed", "false", "v2_stages"]
    worst = [{k: r[k] for k in keep} for r in allr[:5]]
    best = [{k: r[k] for k in keep} for r in allr[-5:][::-1]]
    write_table("exp11_worst_cases", worst)
    write_table("exp11_best_cases", best)
    fails = [r for r in allr if r["SSIM_v2"] < r["SSIM_in"] or r["PSNR_v2"] < r["PSNR_in"] - 0.5]
    write_table("exp11_failure_cases", [{k: r[k] for k in keep} for r in fails] or [{"image": "-", "degradation": "none"}])
    fails1 = [r for r in allr if r["SSIM_v1"] < r["SSIM_in"] or r["PSNR_v1"] < r["PSNR_in"] - 0.5]
    log("exp11", step="failures", v2_failures=len(fails), v1_failures=len(fails1),
        v2_failure_list=[(r["image"], r["degradation"]) for r in fails])
    return allr


def detection(det):
    rows = []
    for f in FLAGS:
        tp = sum(f in t and f in p for t, p in det)
        fp = sum(f not in t and f in p for t, p in det)
        fn = sum(f in t and f not in p for t, p in det)
        tn = len(det) - tp - fp - fn
        rows.append({"flag": f, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
                     "F1": 2 * tp / max(2 * tp + fp + fn, 1)})
    exact = sum(t == p for t, p in det)
    write_table("exp11_detection_test", rows)
    log("exp11", step="detection on test", exact_match=f"{exact}/{len(det)}",
        mean_F1=float(np.mean([r["F1"] for r in rows])))


def real():
    crit_rows, nr_rows = [], []
    test_real = ids("real", "test")
    fig, ax = plt.subplots(3, len(test_real), figsize=(4 * len(test_real), 12))
    for j, sid in enumerate(test_real):
        src = cv2.imread(os.path.join(ROOT, "data", "sources", f"{sid}.png"))
        outs = {}
        t = time.perf_counter()
        outs["v1"], _, _ = v1.run(src, CFG1)
        t1 = time.perf_counter() - t
        t = time.perf_counter()
        outs["v2"], inter, info = run(src, CFG2)
        t2 = time.perf_counter() - t
        d = os.path.join(OUT, "exp11", sid)
        os.makedirs(d, exist_ok=True)
        for name, im in inter:
            cv2.imwrite(os.path.join(d, f"v2_{name}.png"), im)
        cv2.imwrite(os.path.join(d, "v2_final.png"), outs["v2"])
        cv2.imwrite(os.path.join(d, "v1_final.png"), outs["v1"])
        with open(os.path.join(d, "v2_decisions.txt"), "w") as fh:
            fh.write(decision_report(info))
        gi = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        a = no_reference(gi)
        q = np.sort(gi.ravel())
        n25 = len(q) // 4
        for ver, tt in (("v1", t1), ("v2", t2)):
            go = cv2.cvtColor(outs[ver], cv2.COLOR_BGR2GRAY)
            b = no_reference(go)
            qo = np.sort(go.ravel())
            c1 = float(qo[:n25].mean() - q[:n25].mean())
            crit_rows.append({
                "image": sid, "version": ver,
                "C1 shadows (+>=10)": f"{'pass' if c1 >= 10 else 'fail'} ({c1:+.0f})",
                "C2 highlights (<+2%)": f"{'pass' if b['clipped_bright_%'] - a['clipped_bright_%'] < 2 else 'fail'} ({b['clipped_bright_%'] - a['clipped_bright_%']:+.1f})",
                "C3 noise (<=1.5x)": f"{'pass' if b['noise_sigma'] <= 1.5 * a['noise_sigma'] else 'fail'} ({b['noise_sigma'] / max(a['noise_sigma'], 1e-6):.2f}x)",
                "C4 contrast (>=)": f"{'pass' if b['rms_contrast'] >= a['rms_contrast'] else 'fail'} ({b['rms_contrast'] - a['rms_contrast']:+.1f})",
                "time_s": tt})
            nr_rows.append({"image": sid, "version": ver, **{f"{k}_in": v for k, v in a.items()},
                            **{f"{k}_out": v for k, v in b.items()}})
        flags = [f for f, v in info["flags"].items() if v]
        log("exp11", step="real test", image=sid, v2_flags=flags,
            v2_applied=[f"{x['stage']}: {x['algorithm']}" for x in info["decisions"] if x["applied"]])
        for i, (t_, im) in enumerate([("input", src), ("v1", outs["v1"]), ("v2: " + (", ".join(flags) or "no problem detected"), outs["v2"])]):
            ax[i, j].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax[i, j].set_axis_off()
            ax[i, j].set_title(f"{sid} {t_}" if i == 0 else t_, fontsize=8)
    save_fig(fig, "exp11_real_test.png")
    write_table("exp11_real_criteria", crit_rows)
    write_table("exp11_real_noref", nr_rows)


def figures(rows, allr):
    degs = list(DEGRADATIONS)
    fig, ax = plt.subplots(2, 1, figsize=(15, 7))
    x = np.arange(len(degs) + 1)
    labels = ["clean"] + degs
    for a, m in zip(ax, ["SSIM", "PSNR"]):
        for i, (k, col, lab) in enumerate([("in", "#9aa7b8", "degraded input"), ("v1", "#c0504d", "v1 (always-on)"),
                                           ("v2", "#3b6ea8", "v2 (adaptive)")]):
            v = [np.mean([r[f"{m}_{k}"] for r in rows if r["degradation"] == d]) for d in labels]
            a.bar(x + (i - 1) * 0.27, v, 0.27, label=lab, color=col)
        a.set_xticks(x)
        a.set_xticklabels(labels if m == "PSNR" else [], rotation=35, ha="right")
        a.set_ylabel(f"mean {m}" + (" (dB, capped 60)" if m == "PSNR" else ""))
    ax[0].legend(fontsize=8, ncol=3)
    ax[0].set_title("Exp 11: held-out test references (6 images per bar)")
    save_fig(fig, "exp11_test_bars.png")

    picks = allr[:3] + allr[-2:]
    fig, ax = plt.subplots(len(picks), 4, figsize=(13, 3.1 * len(picks)))
    for i, r in enumerate(picks):
        clean = load_clean(r["image"])
        g = load_degraded(r["image"], r["degradation"])
        o1, _, _ = v1.run_gray(g, CFG1)
        o2, _, _ = run_gray(g, CFG2)
        tag = "WORST" if i < 3 else "BEST"
        show(ax[i, 0], clean, f"{tag}: {r['image']} clean")
        show(ax[i, 1], g, f"{r['degradation']}\n{r['PSNR_in']:.1f} dB / {r['SSIM_in']:.3f}")
        show(ax[i, 2], o1, f"v1\n{r['PSNR_v1']:.1f} dB / {r['SSIM_v1']:.3f}")
        show(ax[i, 3], o2, f"v2  missed: {r['missed'] or '-'}  false: {r['false'] or '-'}\n{r['PSNR_v2']:.1f} dB / {r['SSIM_v2']:.3f}")
    save_fig(fig, "exp11_best_worst.png")


def diagnostic(rows):
    """DIAGNOSTIC ONLY (not a new system, nothing is tuned): where do the v2 failures
    come from?  Same frozen v2, but (a) with the true problem labels instead of the
    detector ("oracle detection") and (b) with single stages switched off."""
    out = []
    for sid in ids("reference", "test"):
        clean = load_clean(sid)
        for d in DEGRADATIONS:
            g = load_degraded(sid, d)
            truth = DEGRADATION_LABELS[d]
            o_or, _, _ = run_gray(g, CFG2, flags_override={f: f in truth for f in FLAGS})
            o_ni, _, _ = run_gray(g, CFG2, disable=("illumination",))
            r = next(x for x in rows if x["image"] == sid and x["degradation"] == d)
            a, b = full_reference(clean, o_or), full_reference(clean, o_ni)
            out.append({"image": sid, "degradation": d, "SSIM_v2": r["SSIM_v2"], "PSNR_v2": r["PSNR_v2"],
                        "SSIM_oracle": a["SSIM"], "PSNR_oracle": min(a["PSNR"], CAP),
                        "SSIM_no_illum_stage": b["SSIM"], "PSNR_no_illum_stage": min(b["PSNR"], CAP)})
    summ = []
    for d in list(DEGRADATIONS) + ["ALL"]:
        rr = out if d == "ALL" else [r for r in out if r["degradation"] == d]
        summ.append({"degradation": d, **{k: float(np.mean([r[k] for r in rr])) for k in
                     ("SSIM_v2", "SSIM_oracle", "SSIM_no_illum_stage", "PSNR_v2", "PSNR_oracle", "PSNR_no_illum_stage")}})
    write_table("exp11_diagnostic_oracle", summ)
    allr = summ[-1]
    log("exp11", step="diagnostic (oracle detection / no illumination stage)", **{k: v for k, v in allr.items() if k != "degradation"})


if __name__ == "__main__":
    rows, det = synthetic()
    summaries(rows)
    allr = best_worst(rows)
    detection(det)
    real()
    figures(rows, allr)
    diagnostic(rows)
