"""Exp 3 - Frequency-domain filtering: spectra, ideal/Butterworth/Gaussian low- and
high-pass, effect of the cut-off D0, ringing, and spatial vs frequency smoothing
(quality and processing time)."""
import time

import matplotlib.pyplot as plt
import numpy as np

from common import ids, load_clean, load_degraded, load_real, log, mean_by, save_fig, show, write_table
from dip import frequency as fq
from dip import spatial as sp
from dip.metrics import edge_preservation, full_reference

D0S = [10, 20, 40, 60, 80, 120, 160]
KINDS = ["ideal", "butterworth", "gaussian"]


def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def spectra_figure():
    img = load_clean("U05")
    fig, ax = plt.subplots(3, 4, figsize=(13, 10))
    show(ax[0, 0], img, "U05 (clean)")
    show(ax[0, 1], fq.log_magnitude_spectrum(img), "centred log|F(u,v)|")
    g = load_degraded("U05", "gauss30")
    show(ax[0, 2], g, "gauss30 noise")
    show(ax[0, 3], fq.log_magnitude_spectrum(g), "spectrum: noise raises high-freq floor")
    d0 = 40
    for j, kind in enumerate(KINDS):
        out, det = fq.apply_transfer(g, lambda s, k=kind: fq.lowpass_transfer(s, k, d0), return_details=True)
        show(ax[1, j], u8(det["H"] * 255), f"{kind} LPF H(u,v), D0={d0}")
        r = full_reference(img, u8(out))
        show(ax[2, j], u8(out), f"{kind} LPF: {r['PSNR']:.1f} dB / {r['SSIM']:.3f}")
    hp = fq.freq_highpass(img, "gaussian", 40)
    show(ax[1, 3], u8(np.abs(hp) * 3), "Gaussian HPF D0=40 (|g| x3): edges only")
    hfe = u8(fq.high_frequency_emphasis(img, 40, 1.0, 0.8))
    show(ax[2, 3], hfe, "high-frequency emphasis 1 + 0.8 HPF")
    fig.suptitle("Spectra and transfer functions (D0 in samples of the 2M x 2N padded spectrum)")
    save_fig(fig, "exp3_spectra.png")


def ringing_figure():
    """Ideal LPF ringing on a sharp step edge, compared with Butterworth/Gaussian."""
    step = np.full((256, 256), 50.0)
    step[:, 128:] = 200
    step[96:160, 40:90] = 230
    fig, ax = plt.subplots(2, 4, figsize=(14, 6.4))
    show(ax[0, 0], u8(step), "test pattern (sharp edges)")
    ax[1, 0].plot(step[128], "k", lw=1)
    ax[1, 0].set_title("profile, row 128")
    rows = []
    for j, kind in enumerate(KINDS):
        out = fq.freq_lowpass(step, kind, 30, order=2, pad="reflect")
        show(ax[0, j + 1], u8(out), f"{kind} LPF D0=30")
        ax[1, j + 1].plot(step[128], color="#bbb", lw=1)
        ax[1, j + 1].plot(out[128], color="#c0504d", lw=1.2)
        ax[1, j + 1].set_xlim(0, 255)
        overshoot = float(out[128, 128:200].max() - 200)
        ax[1, j + 1].set_title(f"overshoot {overshoot:.1f} grey levels")
        rows.append({"filter": kind, "D0": 30, "overshoot": overshoot,
                     "undershoot": float(50 - out[128, 100:128].min())})
    fig.suptitle("Ringing: the ideal LPF's sharp cut-off = sinc in space -> oscillations near edges")
    save_fig(fig, "exp3_ringing.png")
    write_table("exp3_ringing", rows)
    log("exp3", step="ringing", **{r["filter"]: r["overshoot"] for r in rows})

    # cut-off sweep for the ideal LPF on a real image
    img = load_clean("U07")
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.6))
    show(ax[0], img, "U07")
    for a, d0 in zip(ax[1:], [10, 30, 60, 120]):
        out = u8(fq.freq_lowpass(img, "ideal", d0))
        r = full_reference(img, out)
        show(a, out, f"ideal LPF D0={d0}\nPSNR {r['PSNR']:.1f}, SSIM {r['SSIM']:.3f}")
    fig.suptitle("Smaller D0 removes more detail and the ringing period grows (~ M/D0)")
    save_fig(fig, "exp3_cutoff_sweep.png")


def quality_and_time():
    rows = []
    dev = ids("reference", "dev")
    for sid in dev:
        clean = load_clean(sid)
        g = load_degraded(sid, "gauss30")
        size = 2 * max(g.shape)
        for kind in KINDS:
            for d0 in D0S:
                t = time.perf_counter()
                out = u8(fq.freq_lowpass(g, kind, d0))
                ms = 1000 * (time.perf_counter() - t)
                rows.append({"domain": "frequency", "filter": kind, "param": d0, "image": sid,
                             **full_reference(clean, out), "EPI": edge_preservation(clean, out), "ms": ms})
        for s in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
            t = time.perf_counter()
            out = u8(sp.gaussian_filter(g, s))
            ms = 1000 * (time.perf_counter() - t)
            rows.append({"domain": "spatial", "filter": "gaussian", "param": s, "image": sid,
                         **full_reference(clean, out), "EPI": edge_preservation(clean, out), "ms": ms,
                         })
    summary = mean_by(rows, ["domain", "filter", "param"], ["PSNR", "SSIM", "EPI", "ms"])
    write_table("exp3_quality_time", summary)
    for kind in KINDS:
        b = max((s for s in summary if s["filter"] == kind and s["domain"] == "frequency"), key=lambda s: s["SSIM"])
        log("exp3", step="best D0 on gauss30", filter=kind, D0=b["param"], SSIM=b["SSIM"], PSNR=b["PSNR"])
    b = max((s for s in summary if s["domain"] == "spatial"), key=lambda s: s["SSIM"])
    log("exp3", step="best spatial gaussian", sigma=b["param"], SSIM=b["SSIM"], PSNR=b["PSNR"])

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    colors = {"ideal": "#c0504d", "butterworth": "#3b6ea8", "gaussian": "#9bbb59"}
    for kind in KINDS:
        ss = sorted((s for s in summary if s["filter"] == kind and s["domain"] == "frequency"), key=lambda s: s["param"])
        ax[0].plot([s["param"] for s in ss], [s["PSNR"] for s in ss], "o-", color=colors[kind], label=kind)
        ax[1].plot([s["param"] for s in ss], [s["SSIM"] for s in ss], "o-", color=colors[kind], label=kind)
    # spatial Gaussian placed at its equivalent cut-off D0 = P / (2 pi sigma)
    P = 2 * 640
    ss = sorted((s for s in summary if s["domain"] == "spatial"), key=lambda s: s["param"])
    eq = [fq.gaussian_sigma_to_d0(s["param"], P) for s in ss]
    ax[0].plot(eq, [s["PSNR"] for s in ss], "k^--", label="spatial Gaussian (equiv. D0)")
    ax[1].plot(eq, [s["SSIM"] for s in ss], "k^--", label="spatial Gaussian (equiv. D0)")
    for a, m in zip(ax[:2], ["PSNR (dB)", "SSIM"]):
        a.set_xscale("log"); a.set_xlabel("cut-off D0"); a.set_ylabel(m)
    ax[0].legend(fontsize=7)
    ax[0].set_title("gauss30 noise, dev images")
    timing = timing_curve()
    ks = [t["k"] for t in timing]
    ax[2].plot(ks, [t["spatial_ms"] for t in timing], "o-", label="spatial convolution (ours)")
    ax[2].plot(ks, [t["fft_ms"] for t in timing], "s-", label="FFT filtering (padded 2Mx2N)")
    ax[2].set_xlabel("kernel size k (k x k)"); ax[2].set_ylabel("time (ms), 640x427 image")
    ax[2].legend(fontsize=7); ax[2].set_title("processing time")
    save_fig(fig, "exp3_quality_time.png")


def timing_curve():
    img = load_clean("sk_rocket").astype(np.float64)
    rows = []
    for k in [3, 5, 9, 15, 21, 31, 41]:
        kern = sp.box_kernel(k)
        _, ts = fq.timed(sp.convolve2d, img, kern)
        _, tf = fq.timed(fq.freq_lowpass, img, "gaussian", 40)
        rows.append({"k": k, "spatial_ms": 1000 * ts, "fft_ms": 1000 * tf})
    write_table("exp3_timing", rows)
    log("exp3", step="timing", rows=rows)
    return rows


def butterworth_order():
    """Effect of the Butterworth order n at a fixed cut-off (D0 = 60): small n behaves
    like a Gaussian (no ringing), large n approaches the ideal filter (ringing)."""
    rows = []
    step = np.full((256, 256), 50.0)
    step[:, 128:] = 200
    for n in [1, 2, 4, 8, 16]:
        out = fq.freq_lowpass(step, "butterworth", 30, order=n)
        over = float(out[128, 128:200].max() - 200)
        q = []
        for sid in ids("reference", "dev"):
            clean = load_clean(sid)
            g = load_degraded(sid, "gauss30")
            q.append(full_reference(clean, u8(fq.freq_lowpass(g, "butterworth", 60, order=n))))
        rows.append({"order n": n, "step overshoot (D0=30)": over,
                     "PSNR gauss30 (D0=60)": float(np.mean([r["PSNR"] for r in q])),
                     "SSIM gauss30 (D0=60)": float(np.mean([r["SSIM"] for r in q]))})
    write_table("exp3_butterworth_order", rows)
    log("exp3", step="butterworth order", rows=rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot([r["order n"] for r in rows], [r["step overshoot (D0=30)"] for r in rows], "o-", color="#c0504d")
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("Butterworth order n"); ax[0].set_ylabel("overshoot (grey levels)")
    ax[1].plot([r["order n"] for r in rows], [r["SSIM gauss30 (D0=60)"] for r in rows], "o-", color="#3b6ea8")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("Butterworth order n"); ax[1].set_ylabel("mean SSIM (gauss30)")
    save_fig(fig, "exp3_butterworth_order.png")


def real_highpass():
    """High-pass / emphasis on a real low-contrast image."""
    f = load_real("U06")
    fig, ax = plt.subplots(1, 4, figsize=(13, 5))
    show(ax[0], f, "U06 input")
    show(ax[1], fq.log_magnitude_spectrum(f), "spectrum")
    show(ax[2], u8(128 + fq.freq_highpass(f, "butterworth", 30)), "Butterworth HPF D0=30 (+128)")
    show(ax[3], u8(fq.high_frequency_emphasis(f, 30, 1.0, 1.0)), "HFE: 1 + 1.0 HPF")
    save_fig(fig, "exp3_highpass_real.png")


if __name__ == "__main__":
    spectra_figure()
    ringing_figure()
    quality_and_time()
    butterworth_order()
    real_highpass()
