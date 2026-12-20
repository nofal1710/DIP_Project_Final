"""Command-line pipeline: process unseen images and save intermediate + final outputs.

Modes
  v2      (default) adaptive pipeline: detects the problems, runs only the needed stages,
          writes the decisions and their reasons (config/pipeline_v2.json)
  v1      original always-on pipeline (config/frozen_pipeline.json), kept for comparison
  manual  v1-style fixed stages with every parameter set on the command line

Examples (Windows: use  python  ;  macOS/Linux: python3)
    python scripts/enhance.py photo.jpg
    python scripts/enhance.py folder_with_images --out outputs/cli
    python scripts/enhance.py noisy.png --reference clean.png         # also MSE/PSNR/SSIM
    python scripts/enhance.py photo.jpg --mode v1
    python scripts/enhance.py photo.jpg --mode manual --order denoise illumination contrast --contrast he --gamma 0.5
    python scripts/enhance.py blurred.png --mode v2 --force motion_blur  # override the detector
"""
import argparse
import glob
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dip import adaptive  # noqa: E402
from dip.detect import FLAGS  # noqa: E402
from dip.metrics import full_reference, no_reference  # noqa: E402
from dip.pipeline import load_frozen, run as run_v1  # noqa: E402
from dip.validation import ImageError  # noqa: E402

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def manual_config(a):
    cfg = load_frozen()
    if a.order:
        cfg["order"] = a.order
    if a.boundary:
        cfg["boundary"] = a.boundary
    for key, stage, field in [("denoise", "denoise", "method"), ("kernel", "denoise", "size"), ("sigma", "denoise", "sigma"),
                              ("d0", "denoise", "d0"), ("illumination", "illumination", "method"),
                              ("contrast", "contrast", "method"), ("clip", "contrast", "clip_limit"),
                              ("sharpen", "sharpen", "method")]:
        v = getattr(a, key)
        if v is not None:
            cfg[stage][field] = v
    if a.gamma is not None:
        cfg["illumination"].update({"method": "gamma", "gamma": a.gamma})
    return cfg


def to_gray(im):
    return im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="image files or folders")
    p.add_argument("--out", default=os.path.join("outputs", "cli"))
    p.add_argument("--mode", choices=["v2", "v1", "manual"], default="v2")
    p.add_argument("--force", nargs="*", choices=FLAGS, help="v2: treat these problems as present (others off)")
    p.add_argument("--order", nargs="+", choices=["denoise", "illumination", "contrast", "sharpen"])
    p.add_argument("--boundary", choices=["zero", "replicate", "reflect", "symmetric", "wrap"])
    p.add_argument("--denoise", choices=["auto", "none", "mean", "median", "gaussian", "freq_gaussian",
                                         "freq_butterworth", "freq_ideal"])
    p.add_argument("--kernel", type=int, help="mean/median kernel size (odd)")
    p.add_argument("--sigma", type=float, help="Gaussian sigma")
    p.add_argument("--d0", type=float, help="frequency cut-off for freq_* denoising")
    p.add_argument("--illumination", choices=["none", "gamma", "auto_gamma", "log", "homomorphic"])
    p.add_argument("--gamma", type=float)
    p.add_argument("--contrast", choices=["none", "stretch", "he", "clahe"])
    p.add_argument("--clip", type=float, help="CLAHE clip limit")
    p.add_argument("--sharpen", choices=["none", "unsharp", "laplacian", "hfe"])
    p.add_argument("--gray", action="store_true", help="process as grayscale")
    p.add_argument("--reference", help="clean reference image (single input only)")
    a = p.parse_args()

    files = []
    for x in a.inputs:
        files += sorted(f for f in glob.glob(os.path.join(x, "*")) if f.lower().endswith(EXT)) if os.path.isdir(x) else [x]
    if not files:
        print("no input images found")
        return 1
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE if a.gray else cv2.IMREAD_COLOR)
        if img is None:
            print(f"cannot read {f} (not an image or unsupported format)")
            continue
        try:
            if a.mode == "v2":
                override = {k: k in a.force for k in FLAGS} if a.force is not None else None
                out, inter, info = adaptive.run(img, flags_override=override)
                log_lines = adaptive.decision_report(info).splitlines()
                extra = {"flags": info["flags"], "features": info["features"], "decisions": info["decisions"]}
            else:
                cfg = load_frozen() if a.mode == "v1" else manual_config(a)
                out, inter, info = run_v1(img, cfg)
                log_lines = info["log"]
                extra = {"config": cfg}
        except ImageError as e:
            print(f"{f}: {e}")
            continue
        d = os.path.join(a.out, os.path.splitext(os.path.basename(f))[0])
        os.makedirs(d, exist_ok=True)
        for n, im in inter:
            cv2.imwrite(os.path.join(d, f"{n}.png"), im)
        cv2.imwrite(os.path.join(d, "final.png"), out)
        metrics = {"input": no_reference(to_gray(img)), "output": no_reference(to_gray(out))}
        if a.reference:
            ref = cv2.imread(a.reference, cv2.IMREAD_GRAYSCALE)
            if ref is None or ref.shape != to_gray(img).shape:
                print("reference missing or of a different size: PSNR/SSIM skipped")
            else:
                metrics["reference_input"] = full_reference(ref, to_gray(img))
                metrics["reference_output"] = full_reference(ref, to_gray(out))
        with open(os.path.join(d, "report.json"), "w") as fh:
            json.dump({"mode": a.mode, "metrics": metrics, "log": log_lines, "times_s": info["times"], **extra},
                      fh, indent=2, default=float)
        with open(os.path.join(d, "decisions.txt"), "w") as fh:
            fh.write("\n".join(log_lines))
        line = f"{f}: {a.mode}, {info['total_time'] * 1000:.0f} ms -> {d}"
        if "reference_output" in metrics:
            r0, r1 = metrics["reference_input"], metrics["reference_output"]
            line += f" | PSNR {r0['PSNR']:.2f}->{r1['PSNR']:.2f} dB, SSIM {r0['SSIM']:.3f}->{r1['SSIM']:.3f}"
        print(line)
        for l_ in log_lines:
            print("   ", l_)
    return 0


if __name__ == "__main__":
    sys.exit(main())
