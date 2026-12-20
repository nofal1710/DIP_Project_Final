"""Exp 9 - Illumination and contrast stages of the adaptive pipeline (dev images only).

a) Uneven illumination: background division (cell size, smoothing, strength),
   homomorphic filtering, CLAHE and global adaptive gamma.  Scored on the set the
   detector actually flags on dev: the 14 'uneven' images PLUS the clean images that are
   false alarms (an uneven-correction that wrecks those is not acceptable).
b) Low light: target mean of the adaptive gamma (one factor at a time).
c) Night scenes: the night target is chosen on the dev night photo U01 with the fixed
   visual criteria C1-C3 (no reference exists, so no PSNR/SSIM).
d) Over-exposure: target mean of the darkening gamma.
e) Low contrast: percentile stretch vs CLAHE vs HE (from scratch).
Writes the "illumination" and "contrast" sections of config/pipeline_v2.json."""
import itertools

import matplotlib.pyplot as plt
import numpy as np

from common import ids, load_clean, load_degraded, load_real, log, mean_by, save_fig, show, write_table
from dip import frequency as fq
from dip import intensity as it
from dip.adaptive import background_correct, load_v2, rules_of, save_v2
from dip.detect import analyze, detect, estimate_noise_sigma_flat
from dip.metrics import full_reference


def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def adaptive_gamma(img, target):
    m = np.clip(img.mean() / 255.0, 1e-3, 0.999)
    return it.gamma_correct(img, float(np.clip(np.log(target) / np.log(m), 0.35, 2.5)))


def uneven_methods():
    M = {"none": lambda f: f,
         "adaptive gamma (global)": lambda f: adaptive_gamma(f, 0.45),
         "CLAHE clip 1.0": lambda f: it.clahe(f, 1.0),
         "CLAHE clip 2.0": lambda f: it.clahe(f, 2.0),
         "homomorphic D0=3": lambda f: u8(fq.homomorphic_filter(f, 3, 0.6, 1.0)),
         "homomorphic D0=6": lambda f: u8(fq.homomorphic_filter(f, 6, 0.5, 1.0))}
    for cell, sig, st in itertools.product([16, 32], [1.0, 2.0, 4.0], [0.5, 0.75, 1.0]):
        M[f"background c{cell} s{sig} a{st}"] = (lambda c, s_, a: lambda f: u8(background_correct(f, c, s_, a)))(cell, sig, st)
    return M


def uneven():
    rules = rules_of(load_v2())
    cases = []
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        cases.append(("uneven", sid, clean, load_degraded(sid, "uneven")))
        if detect(clean, rules)[0]["uneven_illumination"]:
            cases.append(("clean false alarm", sid, clean, clean))
    rows = []
    for name, fn in uneven_methods().items():
        for kind, sid, clean, g in cases:
            rows.append({"method": name, "case": kind, "image": sid, **full_reference(clean, fn(g))})
    summ = mean_by(rows, ["method", "case"], ["PSNR", "SSIM"])
    overall = mean_by(rows, ["method"], ["PSNR", "SSIM"])
    overall.sort(key=lambda r: -r["SSIM"])
    write_table("exp9_uneven_by_case", summ)
    write_table("exp9_uneven_overall", overall)
    best = overall[0]["method"]
    log("exp9", step="uneven", n_cases=len(cases), false_alarms=sum(c[0] != "uneven" for c in cases),
        best=best, top5=[(r["method"], round(r["SSIM"], 4)) for r in overall[:5]])
    return best, summ


def low_light():
    rows = []
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        g = load_degraded(sid, "lowlight")
        for t in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
            rows.append({"target": t, "image": sid, **full_reference(clean, adaptive_gamma(g, t))})
    summ = mean_by(rows, ["target"], ["PSNR", "SSIM"])
    write_table("exp9_lowlight_target", summ)
    # among targets within 0.002 SSIM of the best, take the MILDEST correction
    # (lowest target = least brightening); same principle as the night target
    top = max(r["SSIM"] for r in summ)
    best = min(r["target"] for r in summ if r["SSIM"] >= top - 0.002)
    rows = []
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        g = load_degraded(sid, "overexposure")
        for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
            m = np.clip(g.mean() / 255.0, 1e-3, 0.999)
            out = it.gamma_correct(g, float(np.clip(np.log(t) / np.log(m), 1.0, 2.5)))
            rows.append({"target": t, "image": sid, **full_reference(clean, out)})
    osumm = mean_by(rows, ["target"], ["PSNR", "SSIM"])
    write_table("exp9_overexposure_target", osumm)
    otop = max(r["SSIM"] for r in osumm)
    obest = max(r["target"] for r in osumm if r["SSIM"] >= otop - 0.002)   # mildest darkening
    log("exp9", step="gamma targets", low_light=best, overexposure=obest)
    return best, obest


def night():
    """Night target on the dev night photo U01 with fixed criteria C1-C3."""
    f = load_real("U01")
    feats = analyze(f)
    rows = []
    q = np.sort(f.ravel())
    d_in = q[:len(q) // 4].mean()
    n_in = estimate_noise_sigma_flat(f)
    for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        out = adaptive_gamma(f, t)
        qo = np.sort(out.ravel())
        c1 = qo[:len(qo) // 4].mean() - d_in
        c2 = 100 * ((out >= 250).mean() - (f >= 250).mean())
        c3 = estimate_noise_sigma_flat(out) / max(n_in, 1e-6)
        rows.append({"night target": t, "C1 dark-25% lift": c1, "C2 clipped +%": c2, "C3 noise ratio": c3,
                     "passes C1-C3": bool(c1 >= 10 and c2 < 2 and c3 <= 1.5), "mean after": float(out.mean())})
    write_table("exp9_night_target_U01", rows)
    # minimum sufficient enhancement: the SMALLEST target that meets the visibility
    # criteria (E1 showed that stronger-than-needed enhancement amplifies noise and
    # changes the character of the scene; a night photo should stay a night photo)
    ok = [r["night target"] for r in rows if r["passes C1-C3"]]
    best = min(ok) if ok else 0.30
    log("exp9", step="night target (U01)", U01_mean=feats["mean"], U01_clipped_bright=feats["clipped_bright"],
        passing=ok, chosen=best)
    return best, feats["clipped_bright"]


def contrast():
    M = {"stretch 1-99%": lambda f: it.contrast_stretch(f, 1, 99),
         "stretch 0.5-99.5%": lambda f: it.contrast_stretch(f, 0.5, 99.5),
         "stretch 2-98%": lambda f: it.contrast_stretch(f, 2, 98),
         "CLAHE 1.5": lambda f: it.clahe(f, 1.5), "CLAHE 2.0": lambda f: it.clahe(f, 2.0),
         "HE (scratch)": it.hist_equalize, "none": lambda f: f}
    rows = []
    for sid in ids("reference", "dev"):
        clean = load_clean(sid)
        g = load_degraded(sid, "lowcontrast")
        for n, fn in M.items():
            rows.append({"method": n, "image": sid, **full_reference(clean, fn(g))})
    summ = mean_by(rows, ["method"], ["PSNR", "SSIM"])
    summ.sort(key=lambda r: -r["SSIM"])
    write_table("exp9_lowcontrast_methods", summ)
    log("exp9", step="low contrast", ranking=[(r["method"], round(r["SSIM"], 4), round(r["PSNR"], 2)) for r in summ])
    return summ[0]["method"]


def figure(best_uneven):
    sid = "U05"
    clean = load_clean(sid)
    g = load_degraded(sid, "uneven")
    M = uneven_methods()
    picks = ["none", "adaptive gamma (global)", "CLAHE clip 1.0", "homomorphic D0=3", best_uneven]
    fig, ax = plt.subplots(2, len(picks), figsize=(16, 7))
    cam = load_clean("sk_camera")
    for j, p in enumerate(picks):
        out = M[p](g)
        r = full_reference(clean, out)
        show(ax[0, j], out, f"{p}\n{r['PSNR']:.1f} dB / {r['SSIM']:.3f}")
        o2 = M[p](cam)
        r2 = full_reference(cam, o2)
        show(ax[1, j], o2, f"clean false alarm: {r2['SSIM']:.3f}")
    fig.suptitle("Exp 9: uneven-illumination correction (top: U05 'uneven'; bottom: clean sk_camera that the detector flags)")
    save_fig(fig, "exp9_uneven.png")


def main():
    cfg = load_v2()
    best_uneven, _ = uneven()
    t_low, t_over = low_light()
    t_night, u01_clip = night()
    best_contrast = contrast()
    il = cfg["illumination"]
    if best_uneven.startswith("background"):
        parts = best_uneven.split()
        il.update({"uneven_method": "background", "background_cell": int(parts[1][1:]),
                   "background_sigma": float(parts[2][1:]), "background_strength": float(parts[3][1:])})
    elif best_uneven.startswith("homomorphic"):
        il.update({"uneven_method": "homomorphic", "homomorphic": [3, 0.6, 1.0] if "D0=3" in best_uneven else [6, 0.5, 1.0]})
    elif best_uneven.startswith("CLAHE"):
        il.update({"uneven_method": "clahe", "clahe_clip": float(best_uneven.split()[-1])})
    else:
        il.update({"uneven_method": "none"})
    # night-scene rule: saturated lamp pixels present.  U01 (dev night photo) has
    # 0.10 % pixels >= 250, the synthetic low-light dev images have 0 %; threshold = half
    # of U01's value.
    il.update({"low_light_target": float(t_low), "overexposure_target": float(t_over), "night_target": float(t_night),
               "night_bright_fraction": round(u01_clip / 2, 5)})
    c = cfg["contrast"]
    if best_contrast.startswith("stretch"):
        lo, hi = best_contrast.split()[1].rstrip("%").split("-")
        c.update({"method": "stretch", "low_pct": float(lo), "high_pct": float(hi)})
    elif best_contrast.startswith("CLAHE"):
        c.update({"method": "clahe", "clahe_clip": float(best_contrast.split()[-1])})
    elif best_contrast.startswith("HE"):
        c.update({"method": "he"})
    save_v2(cfg, note=f"illumination/contrast chosen by exp9: uneven={best_uneven}, low-light target={t_low}, "
                      f"over-exposure target={t_over}, night target={t_night}, contrast={best_contrast}")
    figure(best_uneven)


if __name__ == "__main__":
    main()
