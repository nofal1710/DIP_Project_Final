"""Exp 1 - Intensity transformations vs histogram equalisation under low contrast and
uneven illumination.  Also: when does enhancement make the image WORSE?"""
import matplotlib.pyplot as plt
import numpy as np

from common import (hist_plot, ids, load_clean, load_degraded, load_real, log, mean_by,
                    save_fig, show, write_table)
from dip import frequency as fq
from dip import intensity as it
from dip.metrics import estimate_noise_sigma, full_reference, no_reference


def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


METHODS = {
    "none": lambda f: f,
    "gamma 0.5": lambda f: it.gamma_correct(f, 0.5),
    "auto gamma": lambda f: it.auto_gamma(f)[0],
    "log": it.log_transform,
    "stretch 1-99%": it.contrast_stretch,
    "HE (scratch)": it.hist_equalize,
    "CLAHE 2.0": it.clahe,
    "homomorphic": lambda f: u8(fq.homomorphic_filter(f, *HOMO)),
    "homomorphic+CLAHE": lambda f: it.clahe(u8(fq.homomorphic_filter(f, *HOMO))),
}
HOMO = [3, 0.6, 1.0]          # (D0, gamma_L, gamma_H) - overwritten by parameter_sweeps()


def parameter_sweeps():
    """Effect of gamma, CLAHE clip limit and homomorphic cut-off on dev images.
    The best homomorphic setting (by mean SSIM on 'uneven') is used in the comparison."""
    dev = ids("reference", "dev")
    cache = {(s, d): load_degraded(s, d) for s in dev for d in DEGS}
    clean = {s: load_clean(s) for s in dev}

    def score(fn, deg):
        r = [full_reference(clean[s], fn(cache[(s, deg)])) for s in dev]
        return float(np.mean([x["PSNR"] for x in r])), float(np.mean([x["SSIM"] for x in r]))

    rows = []
    for g in [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5]:
        for deg in ["lowlight", "uneven"]:
            p, s = score(lambda f: it.gamma_correct(f, g), deg)
            rows.append({"sweep": "gamma", "value": g, "degradation": deg, "PSNR": p, "SSIM": s})
    for c in [1.0, 1.5, 2.0, 3.0, 4.0, 8.0]:
        for deg in ["lowcontrast", "uneven"]:
            p, s = score(lambda f: it.clahe(f, c), deg)
            rows.append({"sweep": "CLAHE clip", "value": c, "degradation": deg, "PSNR": p, "SSIM": s})
    best = None
    for d0 in [3, 6, 12, 25, 50]:
        for gl in [0.3, 0.6]:
            p, s = score(lambda f: u8(fq.homomorphic_filter(f, d0, gl, 1.0)), "uneven")
            rows.append({"sweep": f"homomorphic D0 (gL={gl})", "value": d0, "degradation": "uneven", "PSNR": p, "SSIM": s})
            if best is None or s > best[0]:
                best = (s, d0, gl)
    HOMO[:] = [best[1], best[2], 1.0]
    write_table("exp1_parameter_sweeps", rows)
    log("exp1", step="homomorphic sweep", best_D0=best[1], best_gL=best[2], SSIM=best[0])

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
    for a, sw in zip(ax, ["gamma", "CLAHE clip", "homomorphic"]):
        keys = sorted({(r["sweep"], r["degradation"]) for r in rows if r["sweep"].startswith(sw)})
        for k in keys:
            rr = [r for r in rows if (r["sweep"], r["degradation"]) == k]
            a.plot([r["value"] for r in rr], [r["SSIM"] for r in rr], "o-", label=f"{k[1]} {k[0][len(sw):]}")
        a.set_xlabel(sw if sw != "homomorphic" else "D0 (padded-spectrum samples)")
        a.set_ylabel("mean SSIM")
        a.legend(fontsize=7)
    ax[2].set_xscale("log")
    fig.suptitle("Parameter sweeps on development images")
    save_fig(fig, "exp1_parameter_sweeps.png")
DEGS = ["lowcontrast", "lowlight", "uneven"]


def quantitative():
    rows = []
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        for deg in DEGS:
            g = load_degraded(sid, deg)
            for m, fn in METHODS.items():
                r = full_reference(clean, fn(g))
                rows.append({"degradation": deg, "method": m, "image": sid, **r})
        # enhancement applied to an image that is ALREADY good
        for m, fn in METHODS.items():
            rows.append({"degradation": "clean (no degradation)", "method": m, "image": sid,
                         **full_reference(clean, fn(clean))})
    summary = mean_by(rows, ["degradation", "method"], ["PSNR", "SSIM"])
    write_table("exp1_intensity_summary", summary)
    write_table("exp1_intensity_all", rows)
    for deg in DEGS + ["clean (no degradation)"]:
        best = max((s for s in summary if s["degradation"] == deg), key=lambda s: s["SSIM"])
        log("exp1", degradation=deg, best_method=best["method"], SSIM=best["SSIM"], PSNR=best["PSNR"])
    return summary


def plot_summary(summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    methods = list(METHODS)
    groups = DEGS + ["clean (no degradation)"]
    colors = ["#3b6ea8", "#c0504d", "#9bbb59", "#8c8c8c"]
    x = np.arange(len(methods))
    for ax, metric in zip(axes, ["PSNR", "SSIM"]):
        for i, (deg, c) in enumerate(zip(groups, colors)):
            vals = [min(next(s[metric] for s in summary if s["degradation"] == deg and s["method"] == m), 40)
                    for m in methods]   # PSNR of the untouched clean image is inf -> capped at 40 for plotting
            ax.bar(x + (i - 1.5) * 0.2, vals, 0.2, label=deg, color=c)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=35, ha="right")
        ax.set_title(f"mean {metric} over {len(ids('reference', 'dev'))} dev images")
    axes[0].legend(fontsize=7)
    save_fig(fig, "exp1_summary.png")


def real_examples():
    sel = ["U04", "U06", "U08", "sk_page"]
    show_m = ["none", "gamma 0.5", "stretch 1-99%", "HE (scratch)", "CLAHE 2.0", "homomorphic+CLAHE"]
    fig, ax = plt.subplots(len(sel), len(show_m), figsize=(14, 11))
    rows = []
    for i, sid in enumerate(sel):
        f = load_real(sid)
        for j, m in enumerate(show_m):
            g = METHODS[m](f)
            show(ax[i, j], g, m if i == 0 else None)
            nr = no_reference(g)
            rows.append({"image": sid, "method": m, **{k: round(v, 2) for k, v in nr.items()}})
        ax[i, 0].set_title(sid, loc="left")
    save_fig(fig, "exp1_real_examples.png")
    write_table("exp1_real_noref", rows)


def failure_cases():
    """Three ways enhancement worsens the image."""
    fig, ax = plt.subplots(3, 4, figsize=(13, 9.5))
    # (a) HE amplifies sensor noise in a dark noisy image
    sid = "U03"
    clean = load_clean(sid)
    g = load_degraded(sid, "combo_lowlight_noise")
    he = it.hist_equalize(g)
    ga = it.auto_gamma(g)[0]
    for j, (im, t) in enumerate([(clean, "clean"), (g, "dark + noise (input)"), (ga, "auto gamma"), (he, "HE")]):
        show(ax[0, j], im, f"{t}\nnoise sigma est. {estimate_noise_sigma(im):.1f}")
    log("exp1", failure="noise amplification", noise_in=estimate_noise_sigma(g),
        noise_gamma=estimate_noise_sigma(ga), noise_he=estimate_noise_sigma(he))
    # (b) HE on a large uniform region (sky) -> false contours / banding, over-enhancement
    f = load_real("U04")
    he = it.hist_equalize(f)
    show(ax[1, 0], f, "U04 input")
    show(ax[1, 1], he, "HE: sky banding, noise boosted")
    crop = (slice(60, 260), slice(150, 330))
    show(ax[1, 2], f[crop], "crop input (x1)")
    show(ax[1, 3], he[crop], "crop HE: posterised clouds")
    log("exp1", failure="HE banding", levels_in_crop=int(len(np.unique(f[crop]))),
        levels_after_HE=int(len(np.unique(he[crop]))))
    # (c) global gamma on uneven illumination: brightens dark side but washes out bright side
    sid = "U05"
    clean = load_clean(sid)
    g = load_degraded(sid, "uneven")
    gm = it.gamma_correct(g, 0.4)
    hm = u8(fq.homomorphic_filter(g, *HOMO))
    for j, (im, t) in enumerate([(g, "uneven (input)"), (gm, "global gamma 0.4"), (hm, "homomorphic"), (clean, "clean")]):
        r = full_reference(clean, im)
        show(ax[2, j], im, f"{t}\nPSNR {r['PSNR']:.1f} dB, SSIM {r['SSIM']:.3f}")
    fig.suptitle("When enhancement worsens the image: (a) noise amplification, (b) HE banding, (c) global op on local problem")
    save_fig(fig, "exp1_failures.png")


def histogram_figure():
    sid = "U08"
    f = load_real(sid)
    outs = [("input", f), ("gamma 0.5", it.gamma_correct(f, 0.5)), ("stretch", it.contrast_stretch(f)),
            ("HE", it.hist_equalize(f)), ("CLAHE", it.clahe(f))]
    fig, ax = plt.subplots(1, len(outs), figsize=(14, 2.2))
    for a, (t, im) in zip(ax, outs):
        hist_plot(a, im, f"{t}: entropy {no_reference(im)['entropy']:.2f}")
    save_fig(fig, "exp1_histograms_U08.png")


if __name__ == "__main__":
    parameter_sweeps()
    s = quantitative()
    plot_summary(s)
    real_examples()
    failure_cases()
    histogram_figure()
