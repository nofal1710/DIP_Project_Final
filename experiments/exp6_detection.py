"""Exp 6 - Automatic degradation detection.

1. Measure the detector features on every DEVELOPMENT image (14 clean references,
   their 14 degradations, and the 6 real development images).
2. For each problem flag, fit a single-feature decision stump (feature, direction,
   threshold) that maximises the F1 score = 2PR/(P+R) on the labelled dev images.
   (A first run maximised balanced accuracy; it favoured recall so strongly that only
   6 of 14 clean dev images were left untouched, i.e. too many false alarms, which
   damage good images.  A run with F_0.5 (precision counted twice) was too cautious:
   motion-blur recall fell to 0.36 and sigma=5 noise was missed, while the
   uneven-illumination false alarms did not go down.  F1 is the final criterion; all
   three runs are in the experiment log.)  Candidate features per flag are listed in CANDIDATES (all interpretable).
3. Save the rules to config/pipeline_v2.json and report per-flag accuracy on dev.
The test images are NOT used here (they are scored once, in Exp 11)."""
import csv
import os

import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, TAB, ids, load_clean, load_degraded, load_real, log, save_fig, write_table
import copy

from dip.adaptive import DEFAULT_V2, load_v2, save_v2
from dip.degrade import DEGRADATION_LABELS, DEGRADATIONS
from dip.detect import FLAGS, analyze, detect

CANDIDATES = {
    "low_light": [("mean", "<"), ("p50", "<"), ("p95", "<")],
    "overexposure": [("mean", ">"), ("p50", ">"), ("p5", ">"), ("clipped_bright", ">")],
    "low_contrast": [("dynamic_range", "<"), ("std", "<")],
    "uneven_illumination": [("illum_trend", ">"), ("illum_unevenness", ">")],
    "gaussian_noise": [("noise_sigma", ">")],
    "salt_pepper": [("impulse_fraction", ">")],
    "gaussian_blur": [("blur_sigma", ">")],
    "motion_blur": [("motion_anisotropy", "<"), ("motion_cepstrum_peak", ">")],
}


def feature_table(split):
    """Features of every labelled image of a split (+ real images, unlabelled)."""
    cache = os.path.join(TAB, f"exp6_features_{split}.csv")
    rows = []
    for sid in ids("reference", split):
        rows.append({"image": sid, "degradation": "clean", "labels": "", **analyze(load_clean(sid))})
        for d in DEGRADATIONS:
            rows.append({"image": sid, "degradation": d, "labels": "+".join(sorted(DEGRADATION_LABELS[d])),
                         **analyze(load_degraded(sid, d))})
    for sid in ids("real", split):
        rows.append({"image": sid, "degradation": "real", "labels": "?", **analyze(load_real(sid))})
    with open(cache, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


BETA = 1.0   # F1


def fit_stump(values, labels, op, criterion="fbeta"):
    """Threshold maximising F1 (or balanced accuracy) for the rule `value op thr`."""
    v = np.asarray(values, float)
    y = np.asarray(labels, bool)
    u = np.unique(v)
    cands = (u[:-1] + u[1:]) / 2 if len(u) > 1 else u
    best = (-1, None)
    for t in cands:
        pred = v < t if op == "<" else v > t
        tp = (pred & y).sum()
        tpr = tp / max(y.sum(), 1)
        tnr = (~pred & ~y).sum() / max((~y).sum(), 1)
        if criterion == "fbeta":
            prec = tp / max(pred.sum(), 1)
            b2 = BETA ** 2
            score = (1 + b2) * prec * tpr / max(b2 * prec + tpr, 1e-12)
        else:
            score = (tpr + tnr) / 2
        if score > best[0] + 1e-12:
            best = (score, float(t))
    return best


def scores(rows, rules):
    out = []
    lab = [r for r in rows if r["labels"] != "?"]
    feats_of = lambda r: {k: float(r[k]) for k in r if k not in ("image", "degradation", "labels")}  # noqa: E731
    for flag in FLAGS:
        y = np.array([flag in r["labels"].split("+") for r in lab])
        pred = np.array([detect(None, rules, features={k: float(r[k]) for k in r if k not in ("image", "degradation", "labels")})[0][flag] for r in lab])
        tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
        fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
        out.append({"flag": flag, "rule": f"{rules[flag][0]} {rules[flag][1]} {rules[flag][2]:.3f}",
                    "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                    "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
                    "F1": 2 * tp / max(2 * tp + fp + fn, 1),
                    "balanced_acc": (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2})
    clean = [r for r in lab if r["degradation"] == "clean"]
    untouched = sum(not any(detect(None, rules, features={k: float(r[k]) for k in r if k not in ("image", "degradation", "labels")})[0].values()) for r in clean)
    return out, untouched, len(clean)


def main():
    rows = feature_table("dev")
    lab = [r for r in rows if r["labels"] != "?"]
    rules, fit_rows = {}, []
    for flag, cands in CANDIDATES.items():
        y = [flag in r["labels"].split("+") for r in lab]
        best = None
        for feat, op in cands:
            bacc, thr = fit_stump([float(r[feat]) for r in lab], y, op)
            bacc2, thr2 = fit_stump([float(r[feat]) for r in lab], y, op, "balanced")
            fit_rows.append({"flag": flag, "feature": feat, "op": op, "threshold_F0.5": thr, "dev_F0.5": bacc,
                             "threshold_balanced_acc": thr2, "dev_balanced_acc": bacc2})
            if best is None or bacc > best[0] + 1e-9:
                best = (bacc, feat, op, thr)
        rules[flag] = (best[1], best[2], round(best[3], 4))
    write_table("exp6_stump_candidates", fit_rows)
    # Exp 6 is the FIRST tuning step: start from the code defaults so that a full re-run
    # (run_all.py) rebuilds config/pipeline_v2.json from scratch, reproducibly.
    cfg = copy.deepcopy(DEFAULT_V2)
    cfg["detection"] = {k: list(v) for k, v in rules.items()}
    save_v2(cfg, note="detection thresholds fitted on dev by exp6_detection.py")
    sc, kept, n = scores(rows, rules)
    write_table("exp6_detection_dev", sc)
    log("exp6", rules={k: list(v) for k, v in rules.items()}, dev_clean_untouched=f"{kept}/{n}",
        mean_F1=float(np.mean([s["F1"] for s in sc])))

    # figure: distribution of the chosen feature per flag (positives vs negatives)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    for ax, flag in zip(axes.ravel(), FLAGS):
        feat, op, thr = rules[flag]
        y = np.array([flag in r["labels"].split("+") for r in lab])
        v = np.array([float(r[feat]) for r in lab])
        ax.hist([v[~y], v[y]], bins=30, stacked=False, color=["#9aa7b8", "#c0504d"], label=["other", flag])
        ax.axvline(thr, color="k", ls="--", lw=1)
        ax.set_title(f"{flag}: {feat} {op} {thr:.3g}", fontsize=8)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Exp 6: detector features on development images (dashed = fitted threshold)")
    save_fig(fig, "exp6_detection_features.png")


if __name__ == "__main__":
    main()
