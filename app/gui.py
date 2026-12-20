"""Interactive GUI - Robust Image Enhancement and Restoration System (v2).

Start from the project root (Windows: same command in the activated venv):
    streamlit run app/gui.py

Sidebar: processing MODE
  Automatic   adaptive v2 exactly as frozen (detect -> only the needed stages)
  Adaptive    v2 with the detector decisions and the main parameters editable
  Manual      fixed stages chosen by hand (v1 style), every parameter exposed
  Original v1 the frozen always-on v1 pipeline (for comparison)
Tabs
  Process            run the selected mode: detection, decisions + reasons, every stage,
                     histograms and spectra before/after, metrics, runtime, downloads
  Compare v1 vs v2   both pipelines on the same image
  Restoration        Wiener deconvolution with editable PSF (Gaussian / motion) and K,
                     compared with the inverse filter, unsharp masking and HFE
  Operation lab      one operation + one slider: predict, change, explain (defence)
  Manual trace       3x3 neighbourhood / histogram mapping step by step
  Degrade            controlled degradations of a clean image
"""
import copy
import datetime as dt
import io
import json
import os
import sys
import time
import traceback
import zipfile

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dip import adaptive  # noqa: E402
from dip import frequency as fq  # noqa: E402
from dip import intensity as it  # noqa: E402
from dip import restoration as rs  # noqa: E402
from dip import spatial as sp  # noqa: E402
from dip.degrade import DEGRADATIONS, degrade  # noqa: E402
from dip.detect import FLAGS  # noqa: E402
from dip.histogram import equalization_mapping, equalize_hist, histogram  # noqa: E402
from dip.metrics import full_reference, no_reference  # noqa: E402
from dip.pipeline import DEFAULT_CONFIG, load_frozen  # noqa: E402
from dip.pipeline import run as run_v1  # noqa: E402
from dip.validation import ImageError  # noqa: E402

OUTPUT_DIR = os.path.join(ROOT, "outputs")
MODES = ["Automatic (adaptive v2)", "Adaptive v2 - editable", "Manual (fixed stages)", "Original v1"]
st.set_page_config(page_title="DIP Enhancement & Restoration", layout="wide")

# --------------------------------------------------------------------------- helpers
def u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def rgb(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode(uploaded, flag=cv2.IMREAD_COLOR):
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    return cv2.imdecode(data, flag)


def limit_size(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def hist_fig(img, title="", h=1.5):
    fig, ax = plt.subplots(figsize=(4, h))
    hh = histogram(to_gray(img))
    ax.fill_between(np.arange(256), hh, color="#3b6ea8", linewidth=0)
    ax.set_xlim(0, 255)
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def dataset_images():
    out = {}
    for folder in ("sources", "clean", "real"):
        d = os.path.join(ROOT, "data", folder)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                out[f"{folder}/{f}"] = os.path.join(d, f)
    d = os.path.join(ROOT, "data", "degraded")
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            out[f"degraded/{f}"] = os.path.join(d, f)
    return out


def image_input(key, allow_dataset=True, label="Input image"):
    src = st.radio(f"{label} source", ["Upload", "Dataset"] if allow_dataset else ["Upload"],
                   horizontal=True, key=key + "_src")
    if src == "Upload":
        up = st.file_uploader(label, type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key=key + "_up")
        if up is None:
            return None, None
        img = decode(up)
        if img is None:
            st.error(f"'{up.name}' could not be decoded as an image (corrupt file or unsupported format).")
        return img, up.name
    imgs = dataset_images()
    name = st.selectbox(label, list(imgs), key=key + "_sel")
    return cv2.imread(imgs[name], cv2.IMREAD_COLOR), name


def reference_for(name):
    """Clean reference of a synthetic dataset image, if it has one."""
    if name and name.startswith("degraded/"):
        sid = os.path.basename(name).split("__")[0]
        return cv2.imread(os.path.join(ROOT, "data", "clean", sid + ".png"), 0)
    return None






def png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def show_error(e):
    if isinstance(e, ImageError):
        st.error(f"Invalid input or parameter: {e}")
    else:
        st.error(f"Processing failed: {type(e).__name__}: {e}")
        with st.expander("details"):
            st.code(traceback.format_exc())


# --------------------------------------------------------------------------- sidebar
def manual_controls(sb):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    stages = ["denoise", "illumination", "contrast", "sharpen"]
    cfg["order"] = sb.multiselect("Stage order (in the order selected)", stages, default=cfg["order"], key="m_order")
    cfg["boundary"] = sb.selectbox("Boundary handling", sp.BOUNDARY_MODES, index=2, key="m_boundary")
    with sb.expander("1. Denoise", expanded=True):
        opts = ["auto", "none", "mean", "median", "gaussian", "freq_gaussian", "freq_butterworth", "freq_ideal"]
        d = cfg["denoise"]
        d["method"] = st.selectbox("method", opts, index=opts.index(d["method"]), key="m_dn")
        if d["method"] in ("mean", "median"):
            d["size"] = st.slider("kernel size", 3, 15, 3, 2, key="m_k")
        if d["method"] == "gaussian":
            d["sigma"] = st.slider("sigma", 0.3, 5.0, 1.0, 0.1, key="m_s")
        if d["method"].startswith("freq"):
            d["d0"] = st.slider("cut-off D0", 5, 300, 60, 5, key="m_d0")
    with sb.expander("2. Illumination", expanded=True):
        opts = ["none", "gamma", "auto_gamma", "log", "homomorphic"]
        il = cfg["illumination"]
        il["method"] = st.selectbox("method", opts, index=opts.index(il["method"]), key="m_il")
        if il["method"] == "gamma":
            il["gamma"] = st.slider("gamma", 0.1, 3.0, 0.6, 0.05, key="m_g")
        if il["method"] == "homomorphic":
            il["d0"] = st.slider("D0", 1, 100, 10, 1, key="m_hd0")
            il["gamma_l"] = st.slider("gamma_L (<1)", 0.1, 1.0, 0.6, 0.05, key="m_gl")
            il["gamma_h"] = st.slider("gamma_H (>=1)", 1.0, 3.0, 1.0, 0.05, key="m_gh")
    with sb.expander("3. Contrast", expanded=True):
        opts = ["none", "stretch", "he", "clahe"]
        c = cfg["contrast"]
        c["method"] = st.selectbox("method", opts, index=opts.index(c["method"]), key="m_ct",
                                   help="he = histogram equalisation implemented from scratch")
        if c["method"] == "clahe":
            c["clip_limit"] = st.slider("clip limit", 0.5, 10.0, 2.0, 0.5, key="m_clip")
            c["tiles"] = st.slider("tiles per side", 2, 16, 8, 1, key="m_tiles")
        if c["method"] == "stretch":
            c["low_pct"] = st.slider("low percentile", 0.0, 10.0, 1.0, 0.5, key="m_lo")
            c["high_pct"] = st.slider("high percentile", 90.0, 100.0, 99.0, 0.5, key="m_hi")
    with sb.expander("4. Sharpen"):
        opts = ["none", "unsharp", "laplacian", "hfe"]
        s = cfg["sharpen"]
        s["method"] = st.selectbox("method", opts, index=0, key="m_sh")
        if s["method"] != "none":
            s["amount"] = st.slider("amount", 0.1, 3.0, 0.5, 0.1, key="m_sha")
        if s["method"] == "unsharp":
            s["sigma"] = st.slider("blur sigma", 0.3, 5.0, 1.0, 0.1, key="m_shs")
        if s["method"] == "hfe":
            s["d0"] = st.slider("D0", 5, 200, 40, 5, key="m_shd0")
    return cfg


def adaptive_controls(sb):
    cfg = adaptive.load_v2()
    sb.caption("Detector decision per problem: auto = use the detector, on/off = force.")
    override = {}
    for f in FLAGS:
        override[f] = sb.selectbox(f, ["auto", "on", "off"], key=f"a_{f}")
    stages = ["impulse", "denoise", "deblur", "illumination", "contrast"]
    cfg["order"] = sb.multiselect("Stage order", stages, default=cfg["order"], key="a_order")
    with sb.expander("Parameters"):
        d = cfg["denoise"]
        d["method"] = st.selectbox("denoise method", ["adaptive_local", "gaussian"],
                                   index=["adaptive_local", "gaussian"].index(d["method"]), key="a_dn")
        d["window"] = st.slider("adaptive filter window", 3, 11, int(d["window"]), 2, key="a_w")
        d["noise_scale"] = st.slider("noise sigma scale", 0.5, 2.0, float(d["noise_scale"]), 0.1, key="a_ns")
        b = cfg["deblur"]
        b["enabled"] = st.checkbox("Wiener deblurring enabled", value=b["enabled"], key="a_db")
        b["K_scale"] = st.slider("Wiener K scale (x noise/signal)", 0.1, 20.0, float(b["K_scale"]), 0.1, key="a_ks")
        b["K_min"] = st.select_slider("Wiener K minimum", [0.0005, 0.001, 0.003, 0.01, 0.03],
                                      value=b["K_min"] if b["K_min"] in [0.0005, 0.001, 0.003, 0.01, 0.03] else 0.003, key="a_kmin")
        il = cfg["illumination"]
        il["uneven_method"] = st.selectbox("uneven-illumination method", ["clahe", "background", "homomorphic"],
                                           index=["clahe", "background", "homomorphic"].index(il["uneven_method"])
                                           if il["uneven_method"] in ("clahe", "background", "homomorphic") else 0, key="a_um")
        il["low_light_target"] = st.slider("low-light target mean", 0.2, 0.6, float(il["low_light_target"]), 0.05, key="a_llt")
        il["night_target"] = st.slider("night-scene target mean", 0.15, 0.5, float(il["night_target"]), 0.05, key="a_nt")
        c = cfg["contrast"]
        c["method"] = st.selectbox("low-contrast method", ["stretch", "clahe", "he"],
                                   index=["stretch", "clahe", "he"].index(c["method"]), key="a_cm")
    flags = None
    if any(v != "auto" for v in override.values()):
        flags = override
    return cfg, flags


def sidebar():
    sb = st.sidebar
    sb.header("Processing mode")
    mode = sb.radio("mode", MODES, key="mode", label_visibility="collapsed")
    settings = {"mode": mode}
    if mode == MODES[0]:
        sb.info("Frozen v2: the detector decides which stages run; parameters come from "
                "config/pipeline_v2.json (fitted on development images only).")
    elif mode == MODES[1]:
        settings["cfg"], settings["override"] = adaptive_controls(sb)
    elif mode == MODES[2]:
        settings["cfg"] = manual_controls(sb)
    else:
        sb.info("Frozen v1: auto-gamma -> CLAHE -> automatic denoising on every image.")
    settings["max_side"] = sb.slider("Resize longest side to (px)", 128, 2048, 640, 64, key="max_side",
                                     help="Large photos are reduced for interactive speed (the dataset uses 640).")
    return settings


def process(img, settings):
    """Run the selected mode. Returns (out, intermediates, info, kind)."""
    m = settings["mode"]
    if m == MODES[0]:
        out, inter, info = adaptive.run(img)
        return out, inter, info, "v2"
    if m == MODES[1]:
        cfg = settings["cfg"]
        if not cfg["order"]:
            raise ImageError("select at least one stage")
        override = settings["override"]
        if override:
            base = adaptive.detect(to_gray(img), adaptive.rules_of(cfg))[0]
            override = {f: (base[f] if v == "auto" else v == "on") for f, v in override.items()}
        out, inter, info = adaptive.run(img, cfg, flags_override=override)
        return out, inter, info, "v2"
    cfg = settings.get("cfg") if m == MODES[2] else load_frozen()
    if not cfg["order"]:
        raise ImageError("select at least one stage")
    out, inter, info = run_v1(img, cfg)
    return out, inter, info, "v1"


# --------------------------------------------------------------------------- tab: process
def show_detection(info):
    f = info["features"]
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.markdown("**Image properties (measured)**")
        keys = [("mean", "mean intensity"), ("std", "standard deviation"), ("dynamic_range", "dynamic range p1-p99"),
                ("clipped_bright", "share of pixels >= 250"), ("impulse_fraction", "impulse fraction"),
                ("noise_sigma", "noise sigma (Immerkaer, flat areas)"), ("blur_sigma", "Gaussian blur sigma (re-blur)"),
                ("motion_cepstrum_peak", "cepstrum peak (motion)"), ("motion_angle", "motion angle (deg)"),
                ("motion_length", "motion length (px)"), ("illum_unevenness", "illumination unevenness")]
        st.table({"property": [k[1] for k in keys], "value": [f"{f[k[0]]:.3f}" for k in keys]})
    with c2:
        st.markdown("**Degradation detection**")
        st.table({"problem": FLAGS, "detected": ["YES" if info["flags"][x] else "no" for x in FLAGS],
                  "rule / reason": [info["detector_reasons"][x] for x in FLAGS]})
    st.markdown("**Decisions (what ran, with which parameters, and why)**")
    st.table({"stage": [d["stage"] for d in info["decisions"]],
              "applied": ["yes" if d["applied"] else "no" for d in info["decisions"]],
              "algorithm / parameters": [d["algorithm"] for d in info["decisions"]],
              "reason": [d["reason"] for d in info["decisions"]]})
    if not any(d["applied"] for d in info["decisions"]):
        st.success("No problem detected: the image is returned unchanged (clean-image preservation).")


def tab_process(settings):
    c1, c2 = st.columns(2)
    with c1:
        img, name = image_input("pipe")
    ref = None
    with c2:
        ref_src = st.radio("Clean reference (optional, enables MSE/PSNR/SSIM)", ["None / automatic", "Upload"],
                           horizontal=True)
        if ref_src == "Upload":
            up = st.file_uploader("reference image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="ref_up")
            if up is not None:
                ref = decode(up, cv2.IMREAD_GRAYSCALE)
                if ref is None:
                    st.error("The reference file could not be read as an image.")
        else:
            ref = reference_for(name)
            if ref is not None:
                st.caption("Using the dataset's clean reference for this synthetic image.")
    if img is None:
        st.info("Upload an image or pick one from the dataset.")
        return
    color = st.checkbox("Process in colour (Y channel of YCrCb)", value=True)
    img = limit_size(img if color else to_gray(img), settings["max_side"])
    if ref is not None and ref.shape != img.shape[:2]:
        ref = cv2.resize(ref, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        st.caption("Reference resized to the input size.")
    try:
        t = time.perf_counter()
        out, inter, info, kind = process(img, settings)
        wall = time.perf_counter() - t
    except Exception as e:  # noqa: BLE001
        show_error(e)
        return

    st.subheader("Original vs processed")
    b1, b2 = st.columns(2)
    b1.image(rgb(img), caption="original", width="stretch")
    b2.image(rgb(out), caption=f"processed ({settings['mode']})", width="stretch")
    h1, h2 = st.columns(2)
    h1.pyplot(hist_fig(img, "histogram before"), clear_figure=True)
    h2.pyplot(hist_fig(out, "histogram after"), clear_figure=True)
    s1, s2 = st.columns(2)
    s1.image(fq.log_magnitude_spectrum(to_gray(img)), caption="centred log magnitude spectrum before", width=360)
    s2.image(fq.log_magnitude_spectrum(to_gray(out)), caption="centred log magnitude spectrum after", width=360)

    if kind == "v2":
        show_detection(info)
    else:
        for line in info["log"]:
            st.caption(line)

    st.subheader("Processing stages")
    cols = st.columns(max(1, len(inter)))
    for col, (n, im) in zip(cols, inter):
        col.image(rgb(im), caption=n, width="stretch")
        col.pyplot(hist_fig(im, n, 1.2), clear_figure=True)
    times = {k: round(v * 1000, 1) for k, v in info["times"].items()}
    st.write(f"Runtime: total **{wall * 1000:.0f} ms**; per stage (ms): {times}")

    metrics = {"no_reference_input": no_reference(to_gray(img)), "no_reference_output": no_reference(to_gray(out))}
    if ref is not None:
        metrics["full_reference_input"] = full_reference(ref, to_gray(img))
        metrics["full_reference_output"] = full_reference(ref, to_gray(out))
    m1, m2 = st.columns(2)
    m1.write("**No-reference descriptors** (input, output)")
    m1.table({k: [round(metrics["no_reference_input"][k], 2), round(metrics["no_reference_output"][k], 2)]
              for k in metrics["no_reference_input"]})
    if ref is not None:
        m2.write("**Full reference vs clean** (input, output)")
        m2.table({k: [round(metrics["full_reference_input"][k], 3), round(metrics["full_reference_output"][k], 3)]
                  for k in ("MSE", "PSNR", "SSIM")})
    else:
        m2.info("No clean reference: MSE/PSNR/SSIM are not computed (no invented scores).")

    st.subheader("Download / save")
    stem = os.path.splitext(os.path.basename(name or "image"))[0]
    params = {"mode": settings["mode"]}
    if kind == "v2":
        params.update({"config": settings.get("cfg") or adaptive.load_v2(), "flags": info["flags"],
                       "features": info["features"], "decisions": info["decisions"]})
        report_txt = adaptive.decision_report(info)
    else:
        params.update({"config": settings.get("cfg") or load_frozen(), "log": info["log"]})
        report_txt = "\n".join(info["log"])
    d1, d2, d3 = st.columns(3)
    d1.download_button("Download processed image (.png)", png_bytes(out), f"{stem}_processed.png", "image/png")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, im in inter + [("final", out)]:
            z.writestr(f"{n}.png", png_bytes(im))
        z.writestr("parameters.json", json.dumps(params, indent=2, default=float))
        z.writestr("metrics.json", json.dumps({**metrics, "runtime_ms": times}, indent=2, default=float))
        z.writestr("decisions.txt", report_txt)
    d2.download_button("Download all stages + parameters + metrics (.zip)", buf.getvalue(), f"{stem}_results.zip",
                       "application/zip")
    if d3.button("Save to outputs/ folder"):
        d = os.path.join(OUTPUT_DIR, dt.datetime.now().strftime("%Y%m%d_%H%M%S_") + stem)
        os.makedirs(d, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
            z.extractall(d)
        st.success(f"Saved to {d}")


# --------------------------------------------------------------------------- tab: compare
def tab_compare(settings):
    img, name = image_input("cmp")
    if img is None:
        st.info("Pick an image to compare the original v1 and the adaptive v2 pipelines.")
        return
    img = limit_size(img, settings["max_side"])
    ref = reference_for(name)
    try:
        t = time.perf_counter()
        o1, _, i1 = run_v1(img, load_frozen())
        t1 = time.perf_counter() - t
        t = time.perf_counter()
        o2, _, i2 = adaptive.run(img)
        t2 = time.perf_counter() - t
    except Exception as e:  # noqa: BLE001
        show_error(e)
        return
    c = st.columns(3)
    c[0].image(rgb(img), caption="input", width="stretch")
    c[1].image(rgb(o1), caption=f"v1 always-on ({t1 * 1000:.0f} ms)", width="stretch")
    c[2].image(rgb(o2), caption=f"v2 adaptive ({t2 * 1000:.0f} ms)", width="stretch")
    for col, im, t_ in zip(c, (img, o1, o2), ("input", "v1", "v2")):
        col.pyplot(hist_fig(im, t_, 1.2), clear_figure=True)
    if ref is not None:
        rows = {"version": ["input", "v1", "v2"]}
        for k in ("MSE", "PSNR", "SSIM"):
            rows[k] = [round(full_reference(ref, to_gray(x))[k], 3) for x in (img, o1, o2)]
        st.table(rows)
    else:
        st.caption("Real image or no reference: compare visually and with the no-reference descriptors.")
        nr = [no_reference(to_gray(x)) for x in (img, o1, o2)]
        st.table({"descriptor": list(nr[0]), "input": [round(v, 2) for v in nr[0].values()],
                  "v1": [round(v, 2) for v in nr[1].values()], "v2": [round(v, 2) for v in nr[2].values()]})
    st.markdown("**v1 log:** " + "; ".join(i1["log"]))
    st.markdown("**v2 decisions:**")
    st.code(adaptive.decision_report(i2))


# --------------------------------------------------------------------------- tab: restoration
def tab_restoration(settings):
    st.caption("Restoration inverts a MODELLED degradation g = h * f + n (Wiener filter); enhancement (unsharp, "
               "high-pass) only boosts edges without a model. Nothing can bring back frequencies the blur destroyed.")
    img, name = image_input("rest")
    if img is None:
        st.info("Pick a blurred image, e.g. degraded/U05__motion15.png or degraded/U03__blur2.png.")
        return
    f = limit_size(to_gray(img), settings["max_side"])
    ref = reference_for(name)
    if ref is not None and ref.shape != f.shape:
        ref = None
    est = st.session_state.get("rest_est")
    if st.button("Estimate the PSF from the image"):
        try:
            a = adaptive.detect(f, adaptive.rules_of(adaptive.load_v2()))[1]
            cfg = adaptive.load_v2()
            est = {"sigma": round(max(a["blur_sigma"], 0.3), 2), "angle": int(round(a["motion_angle"])),
                   "length": int(round(a["motion_length"] + cfg["deblur"]["motion_length_bias"])),
                   "motion": bool(a["motion_cepstrum_peak"] > cfg["detection"]["motion_blur"][2]),
                   "noise": a["noise_sigma"]}
            st.session_state["rest_est"] = est
            # write the estimate straight into the widgets' state
            st.session_state["r_kind"] = "Motion" if est["motion"] else "Gaussian"
            st.session_state["r_sigma"] = float(min(max(est["sigma"], 0.3), 6.0))
            st.session_state["r_len"] = int(min(max(est["length"], 2), 45))
            st.session_state["r_ang"] = int(est["angle"]) % 180
        except Exception as e:  # noqa: BLE001
            show_error(e)
    if est:
        st.info(f"Estimate: {'motion' if est['motion'] else 'Gaussian'} blur; Gaussian sigma {est['sigma']}, "
                f"motion length {est['length']} px at {est['angle']} deg, noise sigma {est['noise']:.1f}")
    kinds = ["Gaussian", "Motion"]
    st.session_state.setdefault("r_kind", "Gaussian")
    st.session_state.setdefault("r_sigma", 2.0)
    st.session_state.setdefault("r_len", 15)
    st.session_state.setdefault("r_ang", 30)
    kind = st.radio("PSF model", kinds, horizontal=True, key="r_kind")
    c = st.columns(4)
    if kind == "Gaussian":
        sigma = c[0].slider("Gaussian sigma", 0.3, 6.0, step=0.05, key="r_sigma")
        psf = rs.gaussian_psf(sigma)
    else:
        length = c[0].slider("motion length (px)", 2, 45, step=1, key="r_len")
        angle = c[1].slider("motion angle (deg)", 0, 179, step=1, key="r_ang")
        psf = rs.motion_psf(length, angle)
    K = c[2].select_slider("Wiener K (noise-to-signal ratio)", [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
                           value=0.003, key="r_K")
    try:
        w, det = rs.wiener_deconvolve(f, psf, K, return_details=True)
        outs = [("input", f), (f"Wiener K={K:g}", u8(w)), ("inverse filter (|H|>0.05)", u8(rs.inverse_filter(f, psf))),
                ("unsharp mask (sigma 2, 1.5)", u8(sp.unsharp_mask(f, 2.0, 1.5))),
                ("high-frequency emphasis", u8(fq.high_frequency_emphasis(f, 60, 1.0, 1.5)))]
    except Exception as e:  # noqa: BLE001
        show_error(e)
        return
    cols = st.columns(len(outs))
    for col, (t_, im) in zip(cols, outs):
        cap = t_
        if ref is not None:
            r = full_reference(ref, im)
            cap += f"  |  {r['PSNR']:.1f} dB / SSIM {r['SSIM']:.3f}"
        col.image(im, caption=cap, width="stretch", clamp=True)
    p1, p2, p3 = st.columns(3)
    big = cv2.resize((psf / psf.max() * 255).astype(np.uint8), (160, 160), interpolation=cv2.INTER_NEAREST)
    p1.image(big, caption=f"PSF h(x,y) {psf.shape[0]}x{psf.shape[1]} (enlarged)")
    Hm = np.log1p(np.abs(det["H"]))
    p2.image(u8(255 * Hm / Hm.max()), caption="|H(u,v)| (log): dark lines = frequencies lost by the blur", width=300)
    Wm = np.log1p(np.abs(det["W"]))
    p3.image(u8(255 * Wm / Wm.max()), caption="|Wiener filter| (log): K limits the gain where |H| ~ 0", width=300)
    st.download_button("Download Wiener result (.png)", png_bytes(u8(w)), "wiener.png", "image/png")


def tab_lab(max_side):
    """One operation, one slider: predict the effect, change it, explain it."""
    img, name = image_input("lab")
    if img is None:
        st.info("Upload an image or pick one from the dataset.")
        return
    f = limit_size(to_gray(img), max_side)
    try:
        _lab_body(f, max_side)
    except Exception as e:  # noqa: BLE001
        show_error(e)


def _lab_body(f, max_side):
    op = st.selectbox("Operation", ["Gamma", "Contrast stretching", "Histogram equalisation (scratch vs OpenCV)",
                                    "CLAHE", "Mean filter", "Median filter", "Gaussian filter",
                                    "Laplacian sharpening", "Adaptive local noise filter", "Frequency low-pass",
                                    "Frequency high-pass", "Homomorphic filter"])
    boundary = st.selectbox("Boundary", sp.BOUNDARY_MODES, index=2) if op in (
        "Mean filter", "Median filter", "Gaussian filter", "Laplacian sharpening", "Adaptive local noise filter") else "reflect"
    extra = None
    curve = None
    if op == "Gamma":
        g = st.slider("gamma", 0.1, 3.0, 1.0, 0.05)
        out = it.gamma_correct(f, g)
        curve = it.gamma_lut(g)
    elif op == "Contrast stretching":
        lo = st.slider("low percentile", 0.0, 20.0, 1.0, 0.5)
        hi = st.slider("high percentile", 80.0, 100.0, 99.0, 0.5)
        out = it.contrast_stretch(f, lo, hi)
    elif op.startswith("Histogram"):
        out, curve = equalize_hist(f)
        diff = int(np.abs(out.astype(int) - cv2.equalizeHist(f)).max())
        st.success(f"max |ours - cv2.equalizeHist| = {diff}")
    elif op == "CLAHE":
        out = it.clahe(f, st.slider("clip limit", 0.5, 10.0, 2.0, 0.5), st.slider("tiles", 2, 16, 8))
    elif op in ("Mean filter", "Median filter"):
        k = st.slider("kernel size", 3, 21, 3, 2)
        out = u8(sp.mean_filter(f, k, boundary) if op == "Mean filter" else sp.median_filter(f, k, boundary))
        if op == "Mean filter":
            ref = cv2.blur(f.astype(np.float64), (k, k), borderType={"zero": cv2.BORDER_CONSTANT,
                           "replicate": cv2.BORDER_REPLICATE, "reflect": cv2.BORDER_REFLECT_101,
                           "symmetric": cv2.BORDER_REFLECT, "wrap": cv2.BORDER_REFLECT_101}[boundary])
            if boundary != "wrap":
                st.caption(f"max |ours - cv2.blur| = {np.abs(sp.mean_filter(f, k, boundary) - ref).max():.2e}")
    elif op == "Gaussian filter":
        s = st.slider("sigma", 0.3, 6.0, 1.0, 0.1)
        out = u8(sp.gaussian_filter(f, s, boundary=boundary))
        st.caption(f"kernel size 2*ceil(3 sigma)+1 = {sp.gaussian_kernel(s).shape[0]}; "
                   f"equivalent frequency cut-off D0 = {fq.gaussian_sigma_to_d0(s, 2 * max(f.shape)):.0f}")
    elif op == "Laplacian sharpening":
        c = st.slider("c", 0.1, 3.0, 1.0, 0.1)
        kind = st.radio("kernel", [4, 8], horizontal=True)
        out = u8(sp.laplacian_sharpen(f, c, kind, boundary))
    elif op == "Adaptive local noise filter":
        from dip.detect import estimate_noise_sigma_flat
        s_hat = estimate_noise_sigma_flat(f)
        w = st.slider("window", 3, 11, 5, 2)
        s_eta = st.slider("noise sigma (sigma_eta)", 1.0, 40.0, float(round(max(s_hat, 1.0), 1)), 0.5)
        st.caption(f"estimated noise sigma of this image: {s_hat:.1f}")
        out = u8(sp.adaptive_local_noise_filter(f, s_eta, w, boundary))
    elif op in ("Frequency low-pass", "Frequency high-pass"):
        kind = st.selectbox("type", ["ideal", "butterworth", "gaussian"])
        d0 = st.slider("cut-off D0", 1, 400, 40)
        n = st.slider("Butterworth order", 1, 10, 2) if kind == "butterworth" else 2
        pad = st.radio("padding", ["reflect", "zero", "none"], horizontal=True)
        trans = fq.lowpass_transfer if op.endswith("low-pass") else fq.highpass_transfer
        g, det = fq.apply_transfer(f, lambda s_: trans(s_, kind, d0, n), pad, return_details=True)
        out = u8(g) if op.endswith("low-pass") else u8(128 + g)
        extra = [("input spectrum (centred)", fq.log_magnitude_spectrum(f)), ("frequency mask H(u,v)", u8(det["H"] * 255)),
                 ("filtered spectrum", u8(255 * np.log1p(np.abs(det["G"])) / np.log1p(np.abs(det["F"])).max()))]
    elif op == "Homomorphic filter":
        d0 = st.slider("D0", 1, 100, 10)
        gl = st.slider("gamma_L", 0.1, 1.0, 0.6, 0.05)
        gh = st.slider("gamma_H", 1.0, 3.0, 1.0, 0.05)
        out = u8(fq.homomorphic_filter(f, d0, gl, gh))

    c = st.columns(2)
    c[0].image(f, caption="input", width="stretch", clamp=True)
    c[1].image(out, caption=op, width="stretch", clamp=True)
    c[0].pyplot(hist_fig(f, "input histogram"), clear_figure=True)
    c[1].pyplot(hist_fig(out, "output histogram"), clear_figure=True)
    if curve is not None:
        fig, ax = plt.subplots(figsize=(3.2, 3))
        ax.plot(curve, color="#c0504d")
        ax.plot([0, 255], [0, 255], ":", color="#999")
        ax.set_xlim(0, 255); ax.set_ylim(0, 255); ax.set_xlabel("r"); ax.set_ylabel("s = T(r)")
        st.pyplot(fig, clear_figure=True)
    if extra:
        cols = st.columns(len(extra))
        for col, (t, im) in zip(cols, extra):
            col.image(im, caption=t, width="stretch", clamp=True)
    nr_in, nr_out = no_reference(f), no_reference(out)
    st.table({k: [round(nr_in[k], 2), round(nr_out[k], 2)] for k in nr_in})


# --------------------------------------------------------------------------- tab 3
def tab_trace():
    st.write("Small examples that can be checked by hand.")
    mode = st.radio("Trace", ["Neighbourhood filter", "Histogram equalisation mapping"], horizontal=True)
    img, name = image_input("trace")
    if img is None:
        default = np.array([[10, 10, 10, 80, 80], [10, 200, 10, 80, 80], [10, 10, 10, 80, 80],
                            [10, 10, 10, 80, 80], [10, 10, 10, 80, 80]], np.uint8)
        st.caption("No image chosen: using the 5x5 example from the report.")
        f = default
    else:
        f = to_gray(img)
    if mode == "Neighbourhood filter":
        x = st.number_input("row x", 0, f.shape[0] - 1, min(1, f.shape[0] - 1))
        y = st.number_input("column y", 0, f.shape[1] - 1, min(1, f.shape[1] - 1))
        filt = st.selectbox("filter", ["mean 3x3", "median 3x3", "Laplacian (N4)", "Gaussian sigma=1 (3x3)"])
        boundary = st.selectbox("boundary ", sp.BOUNDARY_MODES, index=0)
        padded = sp.pad_image(f.astype(np.float64), 1, 1, boundary)
        nb = padded[x:x + 3, y:y + 3]
        st.write("3x3 neighbourhood (after padding):")
        st.table(nb.astype(int))
        if filt == "median 3x3":
            vals = np.sort(nb.ravel())
            st.write("sorted values:", vals.astype(int).tolist(), "-> median =", int(vals[4]))
        else:
            k = {"mean 3x3": sp.box_kernel(3), "Laplacian (N4)": sp.laplacian_kernel(4),
                 "Gaussian sigma=1 (3x3)": sp.gaussian_kernel(1.0, 3)}[filt]
            st.write("kernel w (symmetric, so convolution = correlation):")
            st.table(np.round(k, 4))
            prod = k * nb
            st.write("w * f products:")
            st.table(np.round(prod, 3))
            st.write(f"sum = **{prod.sum():.3f}**")
    else:
        h0 = st.number_input("block top row", 0, max(f.shape[0] - 4, 0), 0)
        w0 = st.number_input("block left column", 0, max(f.shape[1] - 4, 0), 0)
        blk = f[h0:h0 + 4, w0:w0 + 4].astype(np.uint8)
        st.write("4x4 block:")
        st.table(blk)
        h = histogram(blk)
        lv = np.flatnonzero(h)
        cdf = np.cumsum(h)
        lut_tb = equalization_mapping(blk, "textbook")
        lut_cv = equalization_mapping(blk, "opencv")
        st.table({"r_k": lv.tolist(), "n_k": h[lv].tolist(), "p(r_k)": np.round(h[lv] / blk.size, 4).tolist(),
                  "cumulative n": cdf[lv].tolist(),
                  "s_k = round(255*cdf)": lut_tb[lv].tolist(),
                  "s_k (OpenCV formula)": lut_cv[lv].tolist()})
        st.write("equalised block (OpenCV formula):")
        st.table(lut_cv[blk])


# --------------------------------------------------------------------------- tab 4
def tab_degrade(max_side):
    img, name = image_input("deg", label="Clean image")
    if img is None:
        st.info("Upload a clean image.")
        return
    f = limit_size(to_gray(img), max_side)
    names = st.multiselect("Degradations", list(DEGRADATIONS), default=["gauss15", "sp05", "uneven", "lowlight"])
    seed = st.number_input("random seed", 0, 2 ** 31 - 1, 0)
    cols = st.columns(max(1, min(4, len(names))))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("clean.png", cv2.imencode(".png", f)[1].tobytes())
        for i, n in enumerate(names):
            g = degrade(f, n, int(seed))
            r = full_reference(f, g)
            cols[i % len(cols)].image(g, caption=f"{n}: {r['PSNR']:.1f} dB / SSIM {r['SSIM']:.3f}",
                                      width="stretch")
            z.writestr(f"{n}.png", cv2.imencode(".png", g)[1].tobytes())
    st.download_button("Download clean + degraded (.zip)", buf.getvalue(), "degraded.zip", "application/zip")



# --------------------------------------------------------------------------- main
def main():
    st.title("Robust Image Enhancement and Restoration System")
    st.caption("Classical digital image processing only (no learned models). "
               "Mohammad Nofal (12216963) - Amal Al-Deek (12143997)")
    settings = sidebar()
    tabs = st.tabs(["Process", "Compare v1 vs v2", "Restoration (Wiener)", "Operation lab", "Manual trace", "Degrade"])
    with tabs[0]:
        tab_process(settings)
    with tabs[1]:
        tab_compare(settings)
    with tabs[2]:
        tab_restoration(settings)
    with tabs[3]:
        tab_lab(settings["max_side"])
    with tabs[4]:
        tab_trace()
    with tabs[5]:
        tab_degrade(settings["max_side"])


main()
