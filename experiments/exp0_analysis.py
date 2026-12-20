"""Exp 0 - Image analysis: histograms, intensity ranges, neighbourhoods, 4-/8-adjacency."""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from common import (hist_plot, load_clean, load_real, log, save_fig, show, write_table)
from dip.analysis import connected_components, neighbourhood
from dip.histogram import histogram_stats

REPRESENTATIVE = [("U04", "real", "dark / under-exposed"), ("U06", "real", "low contrast (overcast)"),
                  ("U08", "real", "uneven illumination"), ("sk_page", "real", "uneven (document)"),
                  ("U07", "clean", "well exposed (reference)")]


def load(sid, cat):
    return load_real(sid) if cat == "real" else load_clean(sid)


def histograms():
    fig, axes = plt.subplots(2, len(REPRESENTATIVE), figsize=(13, 5.2),
                             gridspec_kw={"height_ratios": [2.2, 1]})
    rows = []
    for j, (sid, cat, desc) in enumerate(REPRESENTATIVE):
        img = load(sid, cat)
        st = histogram_stats(img)
        rows.append({"image": sid, "condition": desc, **{k: round(v, 3) for k, v in st.items()}})
        show(axes[0, j], img, f"{sid}: {desc}")
        hist_plot(axes[1, j], img, f"mean {st['mean']:.0f}, std {st['std']:.0f}, range [{st['p1']:.0f},{st['p99']:.0f}]")
    fig.suptitle("Representative images and their histograms (p1-p99 = robust intensity range)")
    save_fig(fig, "exp0_histograms.png")
    write_table("exp0_histogram_stats", rows)
    log("exp0", step="histogram stats", rows=len(rows))


def neighbourhoods():
    """Print the 5x5 neighbourhood of a pixel on an edge and in a flat region of U08."""
    img = load_real("U08")
    g = cv2.GaussianBlur(img, (0, 0), 2)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))
    grad[:10, :] = grad[-10:, :] = 0
    grad[:, :10] = grad[:, -10:] = 0
    ex, ey = np.unravel_index(np.argmax(grad), grad.shape)
    var = cv2.blur((img.astype(float) - cv2.blur(img.astype(float), (5, 5))) ** 2, (5, 5))
    var[:10, :] = var[-10:, :] = 1e9
    var[:, :10] = var[:, -10:] = 1e9
    fx, fy = np.unravel_index(np.argmin(var), var.shape)
    rows = []
    for name, (x, y) in [("edge", (ex, ey)), ("flat", (fx, fy))]:
        blk = neighbourhood(img, x, y, 5)
        for i, r in enumerate(blk):
            rows.append({"region": name, "centre(x,y)": f"({x},{y})", "row": i,
                         **{f"c{j}": int(v) for j, v in enumerate(r)}})
        log("exp0", step="neighbourhood", region=name, centre=[int(x), int(y)],
            mean=float(blk.mean()), std=float(blk.std()))
    write_table("exp0_neighbourhoods_U08", rows)


def adjacency():
    """Connected components of a thresholded document image with 4- vs 8-adjacency."""
    img = load_real("sk_page")
    # local mean threshold (dark text on uneven background)
    bg = cv2.blur(img.astype(np.float64), (25, 25))
    binary = img.astype(np.float64) < bg - 10
    lab4, n4 = connected_components(binary, 4)
    lab8, n8 = connected_components(binary, 8)
    cv4, _ = cv2.connectedComponents(binary.astype(np.uint8), connectivity=4)
    cv8, _ = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    log("exp0", step="adjacency", n4=n4, n8=n8, opencv_n4=cv4 - 1, opencv_n8=cv8 - 1)

    # tiny illustrative example used in the report
    toy = np.array([[0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 0, 0, 0],
                    [0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 1, 1],
                    [0, 0, 0, 0, 0, 0]], bool)
    t4, tn4 = connected_components(toy, 4)
    t8, tn8 = connected_components(toy, 8)

    rng = np.random.default_rng(1)
    cmap = lambda lab, n: np.vstack([[1, 1, 1], rng.uniform(0.15, 0.85, (n, 3))])[lab]  # noqa: E731
    fig, ax = plt.subplots(1, 5, figsize=(14, 3.2))
    show(ax[0], img, "sk_page (input)")
    ax[1].imshow(binary, cmap="gray_r"); ax[1].set_axis_off(); ax[1].set_title("text mask (local threshold)")
    ax[2].imshow(cmap(lab4, n4)); ax[2].set_axis_off(); ax[2].set_title(f"4-adjacency: {n4} components")
    ax[3].imshow(cmap(lab8, n8)); ax[3].set_axis_off(); ax[3].set_title(f"8-adjacency: {n8} components")
    ax[4].imshow(t8 * 0 + t4, cmap="tab10", vmin=0, vmax=9)
    for (i, j), v in np.ndenumerate(t4):
        if toy[i, j]:
            ax[4].text(j, i, f"{v}|{t8[i, j]}", ha="center", va="center", fontsize=8, color="w")
    ax[4].set_xticks([]); ax[4].set_yticks([])
    ax[4].set_title(f"toy: N4 -> {tn4} objects, N8 -> {tn8}\n(label N4|N8)")
    save_fig(fig, "exp0_adjacency.png")
    write_table("exp0_adjacency", [
        {"image": "sk_page text mask", "4-adjacency (ours)": n4, "8-adjacency (ours)": n8,
         "4 (OpenCV)": cv4 - 1, "8 (OpenCV)": cv8 - 1},
        {"image": "6x6 toy", "4-adjacency (ours)": tn4, "8-adjacency (ours)": tn8,
         "4 (OpenCV)": "-", "8 (OpenCV)": "-"}])


if __name__ == "__main__":
    histograms()
    neighbourhoods()
    adjacency()
