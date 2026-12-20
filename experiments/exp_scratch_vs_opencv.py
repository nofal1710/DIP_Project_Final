"""From-scratch implementations vs OpenCV: accuracy, runtime and boundary handling."""
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import (ROOT, hist_plot, load_clean, load_real, log, manifest, save_fig, show,
                    write_table)
from dip import spatial as sp
from dip.histogram import equalize_hist

BORDERS = {"zero": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE,
           "reflect": cv2.BORDER_REFLECT_101, "symmetric": cv2.BORDER_REFLECT}


def best_time(fn, repeat=3):
    t = np.inf
    for _ in range(repeat):
        s = time.perf_counter()
        fn()
        t = min(t, time.perf_counter() - s)
    return t * 1000


def all_images():
    for r in manifest():
        yield r["id"], (load_clean(r["id"]) if r["category"] == "reference" else load_real(r["id"]))


def histogram_equalisation():
    rows, mismatches, t_ours, t_cv = [], 0, [], []
    for sid, img in all_images():
        ours, lut = equalize_hist(img)
        ref = cv2.equalizeHist(img)
        diff = int(np.abs(ours.astype(int) - ref).max())
        mismatches += diff > 0
        t_ours.append(best_time(lambda: equalize_hist(img)))
        t_cv.append(best_time(lambda: cv2.equalizeHist(img)))
        rows.append({"image": sid, "size": f"{img.shape[1]}x{img.shape[0]}", "max|ours-cv|": diff,
                     "ours_ms": t_ours[-1], "opencv_ms": t_cv[-1]})
    write_table("scratch_he_vs_opencv", rows)
    log("scratch", step="HE vs OpenCV", images=len(rows), images_with_any_difference=mismatches,
        mean_ours_ms=float(np.mean(t_ours)), mean_cv_ms=float(np.mean(t_cv)))

    # figure: before/after, histograms and the mapping T(r) for one dark image
    img = load_real("U04")
    eq, lut = equalize_hist(img)
    fig, ax = plt.subplots(2, 3, figsize=(11, 6), gridspec_kw={"height_ratios": [2, 1]})
    show(ax[0, 0], img, "U04 input")
    show(ax[0, 1], eq, "HE (from scratch)")
    show(ax[0, 2], np.abs(eq.astype(int) - cv2.equalizeHist(img)).astype(np.uint8) * 50,
         "|ours - cv2.equalizeHist| x50 (all zero)")
    hist_plot(ax[1, 0], img, "input histogram")
    hist_plot(ax[1, 1], eq, "equalised histogram")
    cdf = np.cumsum(np.bincount(img.ravel(), minlength=256)) / img.size
    ax[1, 2].plot(lut, label="T(r) look-up table", color="#3b6ea8")
    ax[1, 2].plot(255 * cdf, "--", label="255 x CDF(r)", color="#c0504d")
    ax[1, 2].set_xlim(0, 255); ax[1, 2].legend(); ax[1, 2].set_title("mapping s = T(r)")
    save_fig(fig, "scratch_he.png")


def convolution():
    rows = []
    img = load_clean("U07")
    f = img.astype(np.float64)
    for k in (3, 5, 9, 15):
        box = sp.box_kernel(k)
        for mode, flag in BORDERS.items():
            ours = sp.convolve2d(f, box, mode)
            ref = cv2.filter2D(f, -1, box, borderType=flag)
            rows.append({"kernel": f"mean {k}x{k}", "boundary": mode,
                         "max|ours-cv|": float(np.abs(ours - ref).max()),
                         "ours_ms": best_time(lambda: sp.convolve2d(f, box, mode)),
                         "opencv_ms": best_time(lambda: cv2.filter2D(f, -1, box, borderType=flag))})
    for s in (1.0, 2.0):
        g = sp.gaussian_kernel(s)
        ours = sp.convolve2d(f, g)
        ref = cv2.GaussianBlur(f, (g.shape[0], g.shape[0]), s)
        rows.append({"kernel": f"Gaussian s={s} ({g.shape[0]}x{g.shape[0]})", "boundary": "reflect",
                     "max|ours-cv|": float(np.abs(ours - ref).max()),
                     "ours_ms": best_time(lambda: sp.convolve2d(f, g)),
                     "opencv_ms": best_time(lambda: cv2.GaussianBlur(f, (g.shape[0], g.shape[0]), s))})
    for k in (3, 5):
        ours = sp.median_filter(img, k, "replicate").astype(np.uint8)
        ref = cv2.medianBlur(img, k)
        rows.append({"kernel": f"median {k}x{k}", "boundary": "replicate",
                     "max|ours-cv|": float(np.abs(ours.astype(int) - ref).max()),
                     "ours_ms": best_time(lambda: sp.median_filter(img, k, "replicate")),
                     "opencv_ms": best_time(lambda: cv2.medianBlur(img, k))})
    write_table("scratch_conv_vs_opencv", rows, "{:.2e}")
    log("scratch", step="convolution vs OpenCV", worst_abs_diff=max(r["max|ours-cv|"] for r in rows))


def boundary_effects():
    """Large mean filter near the image corner with each boundary mode."""
    img = load_clean("U07")
    k = 31
    crop = (slice(0, 90), slice(0, 120))
    fig, ax = plt.subplots(1, 6, figsize=(15, 2.8))
    show(ax[0], img[crop], "input (top-left corner)")
    for a, mode in zip(ax[1:], ["zero", "replicate", "reflect", "symmetric", "wrap"]):
        out = np.clip(sp.mean_filter(img, k, mode), 0, 255).astype(np.uint8)
        show(a, out[crop], f"mean {k}x{k}, {mode}")
        log("boundary", mode=mode, corner_mean=float(out[:15, :15].mean()), true_corner_mean=float(img[:15, :15].mean()))
    fig.suptitle("Boundary handling: zero padding darkens the border; wrap brings in the opposite edge")
    save_fig(fig, "scratch_boundary.png")


def boundary_quantitative():
    """Effect of the boundary mode on accuracy: 7x7 mean filter on gauss15 dev images,
    PSNR against the clean reference over the whole image and over the 10-px border band."""
    from common import ids, load_degraded
    from dip.metrics import psnr
    rows = []
    for mode in ["zero", "replicate", "reflect", "symmetric", "wrap"]:
        full, band = [], []
        for sid in ids("reference", "dev"):
            clean = load_clean(sid)
            g = load_degraded(sid, "gauss15")
            out = np.clip(np.round(sp.mean_filter(g, 7, mode)), 0, 255).astype(np.uint8)
            m = np.zeros(clean.shape, bool)
            m[:10, :] = m[-10:, :] = m[:, :10] = m[:, -10:] = True
            full.append(psnr(clean, out))
            band.append(psnr(clean[m], out[m]))
        rows.append({"boundary": mode, "PSNR whole image": float(np.mean(full)), "PSNR 10-px border band": float(np.mean(band))})
    write_table("scratch_boundary_quantitative", rows)
    log("boundary", step="quantitative", rows=rows)


def small_and_odd():
    """Small / odd-sized images: ours vs OpenCV for shapes 1x1 ... 7x5 (all must match)."""
    rows = []
    rng = np.random.default_rng(3)
    for shape in [(1, 1), (1, 7), (2, 3), (3, 3), (5, 4), (7, 5), (6, 6)]:
        img = rng.integers(0, 256, shape).astype(np.uint8)
        k = sp.box_kernel(3)
        worst = 0.0
        for mode, flag in BORDERS.items():
            if mode in ("reflect",) and min(shape) == 1:
                continue      # OpenCV REFLECT_101 needs >= 2 pixels per axis
            ours = sp.convolve2d(img, k, mode)
            ref = cv2.filter2D(img.astype(np.float64), -1, k, borderType=flag)
            worst = max(worst, float(np.abs(ours - ref).max()))
        eq_ok = bool(np.array_equal(equalize_hist(img)[0], cv2.equalizeHist(img)))
        rows.append({"shape": f"{shape[0]}x{shape[1]}", "max |conv ours - cv2|": worst, "HE identical": eq_ok})
    write_table("scratch_small_odd_images", rows, "{:.2e}")


def naive_trace():
    """3x3 example that can be checked by hand (used in the report and the oral exam)."""
    f = np.array([[10, 10, 10, 80],
                  [10, 200, 10, 80],
                  [10, 10, 10, 80],
                  [10, 10, 10, 80]], dtype=np.float64)
    out_mean = sp.convolve2d_naive(f, sp.box_kernel(3), "zero")
    out_med = sp.median_filter(f, 3, "zero")
    lap = sp.convolve2d_naive(f, sp.laplacian_kernel(4), "replicate")
    write_table("trace_3x3", [{"input": str(f.astype(int).tolist()),
                               "mean3x3_zero_pad": str(np.round(out_mean, 2).tolist()),
                               "median3x3_zero_pad": str(out_med.astype(int).tolist()),
                               "laplacian4_replicate": str(lap.astype(int).tolist())}])


if __name__ == "__main__":
    histogram_equalisation()
    convolution()
    boundary_effects()
    boundary_quantitative()
    small_and_odd()
    naive_trace()
