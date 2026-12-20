"""Shared helpers for the experiment scripts (paths, loading, figure/table output, log)."""
import csv
import datetime as _dt
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FIG = os.path.join(ROOT, "results", "figures")
TAB = os.path.join(ROOT, "results", "tables")
OUT = os.path.join(ROOT, "results", "outputs")
LOG = os.path.join(ROOT, "results", "experiment_log.jsonl")
for d in (FIG, TAB, OUT):
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "font.size": 9,
                     "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False})


def manifest():
    with open(os.path.join(ROOT, "data", "manifest.csv")) as f:
        return list(csv.DictReader(f))


def ids(category, split):
    return [r["id"] for r in manifest() if r["category"] == category and r["split"] == split]


def load_clean(sid):
    return cv2.imread(os.path.join(ROOT, "data", "clean", f"{sid}.png"), 0)


def load_real(sid):
    return cv2.imread(os.path.join(ROOT, "data", "real", f"{sid}.png"), 0)


def load_degraded(sid, deg):
    return cv2.imread(os.path.join(ROOT, "data", "degraded", f"{sid}__{deg}.png"), 0)


def save_fig(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_img(name, img):
    cv2.imwrite(os.path.join(OUT, name), img)


def write_table(name, rows, floatfmt="{:.3f}"):
    """Write rows (list of dicts) to results/tables/<name>.csv and .md"""
    if not rows:
        return
    keys = list(rows[0])
    with open(os.path.join(TAB, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)

    with open(os.path.join(TAB, name + ".md"), "w") as f:
        f.write("| " + " | ".join(keys) + " |\n")
        f.write("|" + "---|" * len(keys) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r[k]) for k in keys) + " |\n")


def log(experiment, **entry):
    entry = {"time": _dt.datetime.now().isoformat(timespec="seconds"), "experiment": experiment, **entry}
    with open(LOG, "a") as f:
        f.write(json.dumps(entry, default=float) + "\n")
    print(f"[{experiment}]", {k: v for k, v in entry.items() if k not in ("time", "experiment")})


def show(ax, img, title=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_axis_off()
    if title:
        ax.set_title(title)


def hist_plot(ax, img, title=None, color="#3b6ea8"):
    h = np.bincount(img.ravel(), minlength=256)
    ax.fill_between(np.arange(256), h, color=color, alpha=0.85, linewidth=0)
    ax.set_xlim(0, 255)
    ax.set_yticks([])
    if title:
        ax.set_title(title)


def mean_by(rows, keys, metrics):
    """Group rows by `keys` and average `metrics`."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in groups.items():
        d = dict(zip(keys, g))
        for m in metrics:
            d[m] = float(np.mean([r[m] for r in rs]))
        d["n"] = len(rs)
        out.append(d)
    return out
