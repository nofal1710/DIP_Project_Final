"""Exp 8 - Image restoration of blur: Wiener deconvolution vs enhancement-type sharpening.

Development images only.  Cases: blur2 (Gaussian sigma 2), motion15 (length 15, 30 deg),
combo_blur_noise (Gaussian sigma 2 + noise sigma 5).
a) Wiener with the TRUE PSF: effect of K (incl. K->0 = inverse filter).
b) Wiener with a WRONG PSF (sigma / length / angle errors): sensitivity.
c) PSF estimation accuracy (blur sigma, motion angle, motion length) and the length bias.
d) Wiener with the ESTIMATED PSF and K from the noise estimate: choose K_scale.
e) Comparison with unsharp masking, Laplacian sharpening and high-frequency emphasis.
Writes the "deblur" section of config/pipeline_v2.json."""
import matplotlib.pyplot as plt
import numpy as np

from common import ids, load_clean, load_degraded, log, mean_by, save_fig, show, write_table
from dip import frequency as fq
from dip import restoration as rs
from dip import spatial as sp
from dip.adaptive import load_v2, save_v2
from dip.detect import analyze, estimate_noise_sigma_flat
from dip.metrics import full_reference

CASES = {"blur2": ("gauss", 2.0), "motion15": ("motion", (15, 30)), "combo_blur_noise": ("gauss", 2.0)}
KS = [0.0, 0.0005, 0.001, 0.003, 0.01, 0.03, 0.1]


def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def true_psf(case):
    kind, p = CASES[case]
    return rs.gaussian_psf(p) if kind == "gauss" else rs.motion_psf(*p)


def k_sweep():
    rows = []
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        for case in CASES:
            g = load_degraded(sid, case)
            rows.append({"case": case, "K": "input", "image": sid, **full_reference(clean, g)})
            for K in KS:
                out = rs.inverse_filter(g, true_psf(case), 0.05) if K == 0 else rs.wiener_deconvolve(g, true_psf(case), K)
                rows.append({"case": case, "K": "inverse (|H|>0.05)" if K == 0 else f"{K:g}", "image": sid,
                             **full_reference(clean, u8(out))})
    summ = mean_by(rows, ["case", "K"], ["PSNR", "SSIM"])
    write_table("exp8_wiener_K_true_psf", summ)
    return summ


def mismatch():
    """One parameter wrong at a time, K fixed at 0.003."""
    rows = []
    K = 0.003
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        g = load_degraded(sid, "blur2")
        for s in [1.0, 1.5, 2.0, 2.5, 3.0]:
            rows.append({"case": "blur2 (true sigma 2)", "assumed": f"sigma {s}", "image": sid,
                         **full_reference(clean, u8(rs.wiener_deconvolve(g, rs.gaussian_psf(s), K)))})
        g = load_degraded(sid, "motion15")
        for L in [9, 12, 15, 18, 21]:
            rows.append({"case": "motion15 (true L=15, 30 deg)", "assumed": f"length {L}", "image": sid,
                         **full_reference(clean, u8(rs.wiener_deconvolve(g, rs.motion_psf(L, 30), K)))})
        for a in [0, 15, 30, 45, 60, 90]:
            rows.append({"case": "motion15 (true L=15, 30 deg)", "assumed": f"angle {a}", "image": sid,
                         **full_reference(clean, u8(rs.wiener_deconvolve(g, rs.motion_psf(15, a), K)))})
    summ = mean_by(rows, ["case", "assumed"], ["PSNR", "SSIM"])
    write_table("exp8_psf_mismatch", summ)
    return summ


def estimation():
    rows = []
    for sid in ids("reference", "dev"):
        for case in CASES:
            f = analyze(load_degraded(sid, case))
            rows.append({"image": sid, "case": case, "blur_sigma_est": f["blur_sigma"],
                         "motion_angle_est": f["motion_angle"], "motion_length_est": f["motion_length"],
                         "anisotropy": f["motion_anisotropy"]})
    write_table("exp8_psf_estimation_all", rows)
    m = [r for r in rows if r["case"] == "motion15"]
    ang_err = np.array([min(abs(r["motion_angle_est"] - 30), 180 - abs(r["motion_angle_est"] - 30)) for r in m])
    len_raw = np.array([r["motion_length_est"] for r in m])
    good = ang_err <= 10
    bias = float(np.median(15 - len_raw[good])) if good.any() else 0.0
    b = [r["blur_sigma_est"] for r in rows if r["case"] == "blur2"]
    bn = [r["blur_sigma_est"] for r in rows if r["case"] == "combo_blur_noise"]
    summary = [
        {"quantity": "Gaussian sigma (true 2.0), blur2", "estimate mean": float(np.mean(b)), "std": float(np.std(b))},
        {"quantity": "Gaussian sigma (true 2.0), blur + noise 5", "estimate mean": float(np.mean(bn)), "std": float(np.std(bn))},
        {"quantity": "motion angle error (deg)", "estimate mean": float(np.mean(ang_err)), "std": float(np.std(ang_err))},
        {"quantity": "motion angle within 10 deg", "estimate mean": float(good.mean()), "std": 0.0},
        {"quantity": "motion length raw (true 15)", "estimate mean": float(len_raw.mean()), "std": float(len_raw.std())},
        {"quantity": "length bias (median, angle ok)", "estimate mean": bias, "std": 0.0},
    ]
    # robustness: other motion lengths / angles, generated on the fly from the dev
    # references (fixed parameters, no randomness; NOT part of the dataset)
    rob = []
    for sid in ids("reference", "dev"):
        f0 = load_clean(sid)
        for L, a in [(7, 0), (11, 60), (21, 120), (25, 150)]:
            g = u8(rs.blur(f0, rs.motion_psf(L, a)))
            ang, length, _, peak = rs.estimate_motion_blur(g)
            rob.append({"image": sid, "true": f"L={L}, {a} deg", "angle_err": min(abs(ang - a), 180 - abs(ang - a)),
                        "length_est+bias": length + bias, "length_err": length + bias - L, "peak": peak})
    rsum = []
    for t in sorted({r["true"] for r in rob}):
        rr = [r for r in rob if r["true"] == t]
        rsum.append({"true PSF": t, "mean |angle err| (deg)": float(np.mean([r["angle_err"] for r in rr])),
                     "mean |length err| (px)": float(np.mean([abs(r["length_err"]) for r in rr])),
                     "detected (peak > dev threshold)": sum(r["peak"] > load_v2()["detection"]["motion_blur"][2] for r in rr),
                     "n": len(rr)})
    write_table("exp8_motion_estimation_robustness", rsum)
    log("exp8", step="motion estimation robustness", rows=rsum)
    write_table("exp8_psf_estimation", summary)
    log("exp8", step="PSF estimation", summary=summary)
    return bias


def estimated_psf_and_compare(bias):
    rows = []
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        for case in CASES:
            g = load_degraded(sid, case)
            f = analyze(g)
            s_n = estimate_noise_sigma_flat(g)
            if case == "motion15":
                psf = rs.motion_psf(max(f["motion_length"] + bias, 2), f["motion_angle"])
            else:
                psf = rs.gaussian_psf(max(f["blur_sigma"], 0.3))
            for ks in [0.3, 1, 3, 10]:
                K = rs.wiener_K_from_noise(s_n, g, ks, 0.003)
                rows.append({"case": case, "method": f"Wiener est. PSF, K_scale {ks}", "image": sid,
                             **full_reference(clean, u8(rs.wiener_deconvolve(g, psf, K)))})
            rows.append({"case": case, "method": "Wiener TRUE PSF, K 0.003" if case != "combo_blur_noise" else "Wiener TRUE PSF, K 0.01",
                         "image": sid, **full_reference(clean, u8(rs.wiener_deconvolve(g, true_psf(case), 0.003 if case != "combo_blur_noise" else 0.01)))})
            rows.append({"case": case, "method": "unsharp mask (sigma 2, amount 1.5)", "image": sid,
                         **full_reference(clean, u8(sp.unsharp_mask(g, 2.0, 1.5)))})
            rows.append({"case": case, "method": "Laplacian sharpening (c=1, N8)", "image": sid,
                         **full_reference(clean, u8(sp.laplacian_sharpen(g, 1.0, 8)))})
            rows.append({"case": case, "method": "high-freq. emphasis (D0 60, 1+1.5 HPF)", "image": sid,
                         **full_reference(clean, u8(fq.high_frequency_emphasis(g, 60, 1.0, 1.5)))})
            rows.append({"case": case, "method": "input (no processing)", "image": sid, **full_reference(clean, g)})
    summ = mean_by(rows, ["case", "method"], ["PSNR", "SSIM"])
    write_table("exp8_restoration_vs_sharpening", summ)
    # rule: highest mean SSIM among K_scale values that do not lower the mean PSNR
    # below the degraded input in any case (a restoration must not make the image worse)
    inp = {s["case"]: s["PSNR"] for s in summ if s["method"] == "input (no processing)"}
    cand = {}
    for s in summ:
        if s["method"].startswith("Wiener est. PSF"):
            cand.setdefault(s["method"], []).append((s["SSIM"], s["PSNR"] >= inp[s["case"]]))
    ok = {k: v for k, v in cand.items() if all(x[1] for x in v)}
    if not ok:   # no K avoids a PSNR drop under noise: allow at most 1 dB below the input
        ok = {}
        for s in summ:
            if s["method"].startswith("Wiener est. PSF"):
                ok.setdefault(s["method"], []).append((s["SSIM"], s["PSNR"] >= inp[s["case"]] - 1.0))
        ok = {k: v for k, v in ok.items() if all(x[1] for x in v)} or cand
    best = max(ok, key=lambda k: np.mean([x[0] for x in ok[k]]))
    ks = float(best.split()[-1])
    cfg = load_v2()
    cfg["deblur"].update({"K_scale": ks, "K_min": 0.003, "motion_length_bias": round(bias, 2)})
    save_v2(cfg, note=f"deblur K_scale={ks}, length bias={bias:.2f} chosen by exp8")
    log("exp8", step="choice", K_scale=ks, length_bias=bias)
    return summ


def figures(ksumm):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for case, c in zip(CASES, ["#3b6ea8", "#c0504d", "#9bbb59"]):
        ss = [s for s in ksumm if s["case"] == case and s["K"][0].isdigit()]
        ss.sort(key=lambda s: float(s["K"]))
        inp = next(s for s in ksumm if s["case"] == case and s["K"] == "input")
        for a, m in zip(ax, ["PSNR", "SSIM"]):
            a.plot([float(s["K"]) for s in ss], [s[m] for s in ss], "o-", color=c, label=case)
            a.axhline(inp[m], color=c, ls=":", lw=1)
    for a, m in zip(ax, ["PSNR (dB)", "SSIM"]):
        a.set_xscale("log"); a.set_xlabel("Wiener K"); a.set_ylabel(m)
    ax[0].legend(fontsize=7)
    ax[0].set_title("true PSF; dotted = blurred input")
    save_fig(fig, "exp8_wiener_K.png")

    sid = "U05"
    clean = load_clean(sid)
    g = load_degraded(sid, "motion15")
    crop = (slice(60, 260), slice(120, 360))
    f = analyze(g)
    outs = [("clean", clean), ("motion blur L15, 30 deg", g),
            ("inverse filter", u8(rs.inverse_filter(g, rs.motion_psf(15, 30), 0.05))),
            ("Wiener true PSF K=0.003", u8(rs.wiener_deconvolve(g, rs.motion_psf(15, 30), 0.003))),
            (f"Wiener est. PSF L={f['motion_length']:.0f}+bias, {f['motion_angle']:.0f} deg", None),
            ("Wiener wrong angle (90 deg)", u8(rs.wiener_deconvolve(g, rs.motion_psf(15, 90), 0.003))),
            ("unsharp mask", u8(sp.unsharp_mask(g, 2.0, 1.5)))]
    cfg = load_v2()
    est = u8(rs.wiener_deconvolve(g, rs.motion_psf(f["motion_length"] + cfg["deblur"]["motion_length_bias"], f["motion_angle"]), 0.003))
    outs[4] = (outs[4][0], est)
    fig, ax = plt.subplots(1, 7, figsize=(19, 3.4))
    for a, (t, im) in zip(ax, outs):
        r = full_reference(clean, im)
        show(a, im[crop], f"{t}\n{r['PSNR']:.1f} dB / {r['SSIM']:.3f}")
    fig.suptitle("Exp 8: restoration (Wiener) vs enhancement (unsharp); an inverse filter or a wrong PSF creates ringing / ghosts")
    save_fig(fig, "exp8_restoration_visual.png")


if __name__ == "__main__":
    ks = k_sweep()
    mismatch()
    bias = estimation()
    estimated_psf_and_compare(bias)
    figures(ks)
