"""Exp 7 - Noise-type detection and adaptive denoising (development images only).

a) Noise-type discrimination: confusion between Gaussian and salt-and-pepper flags.
b) Effect of the Gaussian sigma (one factor at a time) for each noise level.
c) Adaptive local noise-reduction filter (Gonzalez 5.3): window size and sigma scale.
d) Harm on clean, strongly textured images where the detector raises a false noise
   alarm (cv_baboon, cv_board): how much does each denoiser damage them?
The best rule is written to config/pipeline_v2.json ("denoise")."""
import time

import matplotlib.pyplot as plt
import numpy as np

from common import ids, load_clean, load_degraded, log, mean_by, save_fig, show, write_table
from dip import spatial as sp
from dip.adaptive import load_v2, rules_of, save_v2
from dip.detect import detect, estimate_noise_sigma_flat
from dip.metrics import edge_preservation, full_reference

NOISY = ["combo_blur_noise", "gauss15", "gauss30"]          # sigma 5, 15, 30
SIGMAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
WINDOWS = [3, 5, 7, 9]
SCALES = [0.8, 1.0, 1.2, 1.5]
TEXTURED_CLEAN = ["cv_baboon", "cv_board"]


def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def noise_type_confusion():
    rules = rules_of(load_v2())
    rows = []
    for sid in ids("reference", "dev"):
        for d in ["gauss15", "gauss30", "combo_blur_noise", "sp05", "sp15", "combo_uneven_sp"]:
            fl, feats, _ = detect(load_degraded(sid, d), rules)
            rows.append({"true": "gaussian" if d in ("gauss15", "gauss30", "combo_blur_noise") else "salt_pepper",
                         "deg": d, "flag_gaussian": fl["gaussian_noise"], "flag_sp": fl["salt_pepper"],
                         "noise_sigma_est": feats["noise_sigma"]})
    table = []
    for true in ("gaussian", "salt_pepper"):
        rr = [r for r in rows if r["true"] == true]
        table.append({"true noise": true, "n": len(rr),
                      "flagged Gaussian": sum(r["flag_gaussian"] for r in rr),
                      "flagged salt&pepper": sum(r["flag_sp"] for r in rr),
                      "flagged neither": sum(not r["flag_gaussian"] and not r["flag_sp"] for r in rr)})
    write_table("exp7_noise_type_confusion", table)
    sig = {d: np.array([r["noise_sigma_est"] for r in rows if r["deg"] == d]) for d in ("combo_blur_noise", "gauss15", "gauss30")}
    est = [{"true sigma": t, "degradation": d, "estimated mean": float(sig[d].mean()), "estimated std": float(sig[d].std())}
           for t, d in ((5, "combo_blur_noise"), (15, "gauss15"), (30, "gauss30"))]
    write_table("exp7_noise_estimation", est)
    log("exp7", step="noise type confusion", table=table, estimation=est)


def sweep():
    rows = []
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        cases = [(d, load_degraded(sid, d)) for d in NOISY]
        if sid in TEXTURED_CLEAN:
            cases.append(("clean (false alarm)", clean))
        for d, g in cases:
            s_hat = estimate_noise_sigma_flat(g)
            base = full_reference(clean, g)
            rows.append({"case": d, "method": "none", "param": "-", "image": sid, "sigma_hat": s_hat, **base,
                         "EPI": edge_preservation(clean, g), "ms": 0.0})
            for s in SIGMAS:
                t = time.perf_counter()
                out = u8(sp.gaussian_filter(g, s))
                rows.append({"case": d, "method": "gaussian", "param": s, "image": sid, "sigma_hat": s_hat,
                             **full_reference(clean, out), "EPI": edge_preservation(clean, out),
                             "ms": 1000 * (time.perf_counter() - t)})
            for w in WINDOWS:
                for sc in SCALES:
                    t = time.perf_counter()
                    out = u8(sp.adaptive_local_noise_filter(g, s_hat * sc, w))
                    rows.append({"case": d, "method": "adaptive_local", "param": f"w{w} x{sc}", "image": sid,
                                 "sigma_hat": s_hat, **full_reference(clean, out), "EPI": edge_preservation(clean, out),
                                 "ms": 1000 * (time.perf_counter() - t)})
            for k in (3, 5):
                out = u8(sp.median_filter(g, k))
                rows.append({"case": d, "method": "median", "param": k, "image": sid, "sigma_hat": s_hat,
                             **full_reference(clean, out), "EPI": edge_preservation(clean, out), "ms": 0.0})
    summ = mean_by(rows, ["case", "method", "param"], ["PSNR", "SSIM", "EPI", "ms", "sigma_hat"])
    write_table("exp7_denoise_sweep", summ)
    return rows, summ


def choose(rows, summ):
    cfg = load_v2()
    # Gaussian: best sigma per noise case -> fit sigma_f = a * sigma_hat (least squares through 0)
    best_s = {}
    for d in NOISY:
        b = max((s for s in summ if s["case"] == d and s["method"] == "gaussian"), key=lambda s: s["SSIM"])
        best_s[d] = (b["param"], b["sigma_hat"])
    x = np.array([v[1] for v in best_s.values()])
    y = np.array([v[0] for v in best_s.values()])
    a = float((x @ y) / (x @ x))

    # adaptive local: single (window, scale) with best mean SSIM over the noisy cases
    cand = {}
    for s in summ:
        if s["method"] == "adaptive_local" and s["case"] in NOISY:
            cand.setdefault(s["param"], []).append(s["SSIM"])
    best_al = max(cand, key=lambda k: np.mean(cand[k]))
    w = int(best_al.split()[0][1:])
    sc = float(best_al.split()[1][1:])

    # compare both rules image by image on the noisy dev cases
    comp = []
    for d in NOISY:
        rr_g, rr_a = [], []
        for sid in ids("reference", "dev"):
            clean = load_clean(sid)
            g = load_degraded(sid, d)
            s_hat = estimate_noise_sigma_flat(g)
            og = u8(sp.gaussian_filter(g, float(np.clip(a * s_hat, 0.6, 2.5))))
            oa = u8(sp.adaptive_local_noise_filter(g, s_hat * sc, w))
            rr_g.append(full_reference(clean, og))
            rr_a.append(full_reference(clean, oa))
        for name, rr in (("gaussian rule", rr_g), ("adaptive local", rr_a)):
            comp.append({"case": d, "method": name, "PSNR": float(np.mean([r["PSNR"] for r in rr])),
                         "SSIM": float(np.mean([r["SSIM"] for r in rr]))})
    harm = [s for s in summ if s["case"] == "clean (false alarm)" and (
        (s["method"] == "adaptive_local" and s["param"] == best_al) or s["method"] == "none" or
        (s["method"] == "gaussian" and s["param"] == 1.0))]
    write_table("exp7_rule_comparison", comp)
    write_table("exp7_false_alarm_harm", harm)
    mean_g = np.mean([c["SSIM"] for c in comp if c["method"] == "gaussian rule"])
    mean_a = np.mean([c["SSIM"] for c in comp if c["method"] == "adaptive local"])
    method = "adaptive_local" if mean_a >= mean_g else "gaussian"
    cfg["denoise"].update({"method": method, "window": w, "noise_scale": sc, "gauss_a": round(a, 4)})
    save_v2(cfg, note=f"denoise rule chosen by exp7 (adaptive local SSIM {mean_a:.3f} vs Gaussian rule {mean_g:.3f})")
    log("exp7", step="choice", gaussian_best_sigma=best_s, gauss_a=a, adaptive_best=best_al,
        mean_SSIM_gaussian_rule=float(mean_g), mean_SSIM_adaptive=float(mean_a), chosen=method)
    return a, w, sc


def figures(summ, a, w, sc):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for d, c in zip(NOISY, ["#9bbb59", "#3b6ea8", "#c0504d"]):
        ss = sorted((s for s in summ if s["case"] == d and s["method"] == "gaussian"), key=lambda s: s["param"])
        ax[0].plot([s["param"] for s in ss], [s["SSIM"] for s in ss], "o-", color=c, label=d)
        ax[1].plot([s["param"] for s in ss], [s["EPI"] for s in ss], "o-", color=c, label=d)
    ax[0].set_xlabel("Gaussian sigma"); ax[0].set_ylabel("mean SSIM"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("Gaussian sigma"); ax[1].set_ylabel("edge preservation (EPI)")
    ax[0].set_title("effect of Gaussian sigma (dev)")
    for d, c in zip(NOISY, ["#9bbb59", "#3b6ea8", "#c0504d"]):
        ss = [s for s in summ if s["case"] == d and s["method"] == "adaptive_local" and s["param"].endswith(f"x{sc}")]
        ss.sort(key=lambda s: int(s["param"].split()[0][1:]))
        ax[2].plot([int(s["param"].split()[0][1:]) for s in ss], [s["SSIM"] for s in ss], "s-", color=c, label=d)
    ax[2].set_xlabel(f"adaptive filter window (sigma scale {sc})"); ax[2].set_ylabel("mean SSIM")
    ax[2].set_title("adaptive local filter")
    save_fig(fig, "exp7_denoise.png")

    sid = "U05"
    clean = load_clean(sid)
    g = load_degraded(sid, "gauss15")
    s_hat = estimate_noise_sigma_flat(g)
    crop = (slice(80, 260), slice(140, 340))
    outs = [("clean", clean), ("gauss15", g),
            (f"Gaussian sigma {np.clip(a * s_hat, .6, 2.5):.2f}", u8(sp.gaussian_filter(g, float(np.clip(a * s_hat, .6, 2.5))))),
            (f"adaptive local w{w}", u8(sp.adaptive_local_noise_filter(g, s_hat * sc, w))),
            ("median 3x3", u8(sp.median_filter(g, 3)))]
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.6))
    for a_, (t, im) in zip(ax, outs):
        r = full_reference(clean, im)
        show(a_, im[crop], f"{t}\n{r['PSNR']:.1f} dB / {r['SSIM']:.3f}")
    save_fig(fig, "exp7_denoise_visual.png")


if __name__ == "__main__":
    noise_type_confusion()
    rows, summ = sweep()
    a, w, sc = choose(rows, summ)
    figures(summ, a, w, sc)
