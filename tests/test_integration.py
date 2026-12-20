"""Integration tests: dataset integrity, reproducibility, and the full v1 / v2 pipelines
(including colour and edge-case images).  Run:  python -m pytest -q tests"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import zlib

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dip import adaptive, pipeline        # noqa: E402
from dip.degrade import DEGRADATIONS, degrade  # noqa: E402
from dip.metrics import ssim              # noqa: E402


def read_csv(name):
    with open(os.path.join(ROOT, "data", name)) as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- dataset
def test_dataset_counts_and_split():
    m = read_csv("manifest.csv")
    assert len(m) >= 30 and len({r["id"] for r in m}) == len(m)
    test = [r for r in m if r["split"] == "test"]
    assert len(test) >= 10
    assert {r["split"] for r in m} == {"dev", "test"}
    for r in m:
        assert os.path.exists(os.path.join(ROOT, r["filename"]))
        for field in ("source", "license", "author", "original_url"):
            assert r[field].strip(), f"{r['id']} has an empty {field} (use MISSING instead)"


def test_degraded_pairs_match_manifest_split_and_seed():
    m = {r["id"]: r for r in read_csv("manifest.csv")}
    deg = read_csv("degradations.csv")
    refs = [i for i, r in m.items() if r["category"] == "reference"]
    assert len(deg) == len(refs) * len(DEGRADATIONS)
    for r in deg:
        assert r["split"] == m[r["id"]]["split"]                       # no split leakage
        assert int(r["seed"]) == zlib.crc32(f"{r['id']}:{r['degradation']}".encode())
        assert os.path.exists(os.path.join(ROOT, r["file"]))


def test_degradations_are_reproducible_from_seed():
    m = read_csv("manifest.csv")
    ref = next(r["id"] for r in m if r["category"] == "reference")
    clean = cv2.imread(os.path.join(ROOT, "data", "clean", f"{ref}.png"), 0)
    for d in ("gauss15", "sp05", "uneven", "motion15"):
        seed = zlib.crc32(f"{ref}:{d}".encode())
        stored = cv2.imread(os.path.join(ROOT, "data", "degraded", f"{ref}__{d}.png"), 0)
        assert np.array_equal(degrade(clean, d, seed), stored)


def test_no_test_image_used_in_tuning():
    """Tuning experiments only read 'dev' ids (checked on the saved feature table)."""
    test_ids = {r["id"] for r in read_csv("manifest.csv") if r["split"] == "test"}
    path = os.path.join(ROOT, "results", "tables", "exp6_features_dev.csv")
    if not os.path.exists(path):
        pytest.skip("run experiments first")
    with open(path) as f:
        used = {r["image"] for r in csv.DictReader(f)}
    assert not (used & test_ids)


def test_frozen_configs_exist():
    v2 = json.load(open(os.path.join(ROOT, "config", "pipeline_v2.json")))
    assert v2.get("frozen") is True
    assert os.path.exists(os.path.join(ROOT, "config", "frozen_pipeline.json"))


# --------------------------------------------------------------------------- pipelines
def sample(name):
    return cv2.imread(os.path.join(ROOT, "data", name), cv2.IMREAD_UNCHANGED)


EDGE = {"black": np.zeros((40, 50), np.uint8), "white": np.full((40, 50), 255, np.uint8),
        "constant": np.full((41, 37), 90, np.uint8),
        "small": np.random.default_rng(0).integers(0, 256, (9, 7)).astype(np.uint8),
        "odd": np.random.default_rng(1).integers(0, 256, (61, 47)).astype(np.uint8)}


@pytest.mark.parametrize("name", list(EDGE))
def test_v2_edge_case_images(name):
    out, inter, info = adaptive.run(EDGE[name])
    assert out.shape == EDGE[name].shape and out.dtype == np.uint8
    assert len(info["decisions"]) == len(adaptive.load_v2()["order"])


@pytest.mark.parametrize("name", list(EDGE))
def test_v1_edge_case_images(name):
    out, _, _ = pipeline.run(EDGE[name])
    assert out.shape == EDGE[name].shape


def test_v2_colour_and_gray():
    colour = sample("sources/U03.png")
    out, inter, info = adaptive.run(colour)
    assert out.shape == colour.shape and out.dtype == np.uint8
    gray = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
    out_g, _, info_g = adaptive.run(gray)
    assert out_g.ndim == 2
    assert info["flags"] == info_g["flags"]          # colour = luminance decisions
    rgba = np.dstack([colour, np.full(colour.shape[:2], 255, np.uint8)])
    assert adaptive.run(rgba)[0].shape == colour.shape


def test_clean_image_preserved():
    """A clean reference with no detected problem must come back unchanged."""
    for sid in ("U03", "U05"):
        clean = sample(f"clean/{sid}.png")
        out, _, info = adaptive.run(clean)
        if not any(info["flags"].values()):
            assert np.array_equal(out, clean)
        else:
            assert ssim(clean, out) > 0.85


def test_v2_improves_typical_degradations():
    clean = sample("clean/U03.png")
    for d in ("gauss15", "sp15", "blur2", "lowlight"):
        g = sample(f"degraded/U03__{d}.png")
        out, _, info = adaptive.run(g)
        assert ssim(clean, out) > ssim(clean, g), d
        assert any(x["applied"] for x in info["decisions"]), d


def test_decisions_are_logged():
    g = sample("degraded/U03__sp15.png")
    _, _, info = adaptive.run(g)
    rep = adaptive.decision_report(info)
    assert "salt_pepper" in rep and "median" in rep
    imp = next(d for d in info["decisions"] if d["stage"] == "impulse")
    assert imp["applied"] and "salt & pepper" in imp["reason"]


def test_pipeline_is_deterministic():
    g = sample("degraded/U05__combo_uneven_noise_blur.png")
    a = adaptive.run(g)[0]
    b = adaptive.run(g)[0]
    assert hashlib.md5(a.tobytes()).hexdigest() == hashlib.md5(b.tobytes()).hexdigest()


def test_cli_end_to_end(tmp_path):
    src = os.path.join(ROOT, "data", "degraded", "U03__gauss15.png")
    ref = os.path.join(ROOT, "data", "clean", "U03.png")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "enhance.py"), src, "--out", str(tmp_path),
                        "--reference", ref], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    d = tmp_path / "U03__gauss15"
    assert (d / "final.png").exists() and (d / "report.json").exists()
    rep = json.load(open(d / "report.json"))
    assert rep["metrics"]["reference_output"]["SSIM"] > rep["metrics"]["reference_input"]["SSIM"]


def test_cli_rejects_unreadable_file(tmp_path):
    bad = tmp_path / "not_an_image.png"
    bad.write_text("hello")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "enhance.py"), str(bad), "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT)
    assert "cannot read" in r.stdout
