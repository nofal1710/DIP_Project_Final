"""Build the project dataset from data/raw/ (deterministic, fixed seeds).

Outputs
  data/sources/<id>.png        colour source, longest side resized to 640 px (INTER_AREA)
  data/clean/<id>.png          grayscale clean reference      (category = reference)
  data/real/<id>.png           grayscale real degraded image  (category = real)
  data/degraded/<id>__<deg>.png  synthetic degradations of every clean reference
  data/manifest.csv            provenance, category, real-degradation notes, split
  data/degradations.csv        one row per synthetic image with its seed

Run from the project root:  python scripts/make_dataset.py
"""
import csv
import os
import sys
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dip.degrade import DEGRADATION_LABELS, DEGRADATION_PARAMS, DEGRADATIONS, degrade  # noqa: E402

MAX_SIDE = 640
TEAM = "Team photograph (smartphone)"
TEAM_AUTHOR = "Mohammad Nofal (photographer of all 11 team photos)"
TEAM_LIC = "Own work of the team (photographer Mohammad Nofal); used for this course project"
SK = "scikit-image bundled test image"
SK_URL = "https://github.com/scikit-image/scikit-image/tree/main/skimage/data"
CV = "OpenCV sample image"
CV_URL = "https://github.com/opencv/opencv/tree/4.x/samples/data"
CV_LIC = "NOT DOCUMENTED per image; OpenCV repository licence Apache-2.0"
CV_AUTH = "NOT DOCUMENTED in the OpenCV repository"

# Provenance of the scikit-image images is taken from the docstrings of skimage.data
# (scikit-image 0.2x).  Nothing below is guessed: unknown fields say MISSING.
SK_INFO = {
    "camera": ("Lav Varshney", "CC0", "https://github.com/scikit-image/scikit-image/issues/3927"),
    "coffee": ("Rachel Michetti (courtesy Pikolo Espresso Bar)", "CC0", SK_URL),
    "chelsea": ("Stefan van der Walt", "CC0", SK_URL),
    "rocket": ("SpaceX", "Public domain", "https://www.flickr.com/photos/spacexphotos/16511594820/"),
    "coins": ("Brooklyn Museum Collection", "No known copyright restrictions",
              "https://www.brooklynmuseum.org/opencollection/archives/image/51611"),
    "brick": ("CC0Textures (Bricks25), modified by scikit-image", "CC0", "https://cc0textures.com/view.php?tex=Bricks25"),
    "page": ("NOT DOCUMENTED by scikit-image (no image-specific author)",
             "BSD-3-Clause (scikit-image repository licence, 'Files: *'); no image-specific licence documented",
             "https://gitlab.com/scikit-image/data/-/raw/5c090b56df3988d988ff97928e2ef2d2cbe38e1b/page.png"),
    "moon": ("NOT DOCUMENTED by scikit-image (no image-specific author)",
             "BSD-3-Clause (scikit-image repository licence, 'Files: *'); no image-specific licence documented",
             "https://gitlab.com/scikit-image/data/-/raw/5c090b56df3988d988ff97928e2ef2d2cbe38e1b/moon.png"),
}

# Evidence for each provenance entry (where the information was found)
EVIDENCE = {
    "sk_camera": "skimage.data.camera docstring", "sk_coffee": "skimage.data.coffee docstring",
    "sk_chelsea": "skimage.data.chelsea docstring", "sk_rocket": "skimage.data.rocket docstring",
    "sk_coins": "skimage.data.coins docstring", "sk_brick": "skimage.data.brick docstring",
    "sk_page": "skimage.data.page docstring (no source given); scikit-image LICENSE.txt; download URL from skimage/data/_registry.py",
    "sk_moon": "skimage.data.moon docstring (no source given); scikit-image LICENSE.txt; download URL from skimage/data/_registry.py",
    "cv_graf1": "same image as frame 1 of the 'Graffiti' sequence of the Oxford VGG Affine Covariant Regions dataset "
                "(OpenCV ships its ground-truth homography as samples/data/H1to3p.xml)",
    "cv_rubberwhale1": "frame of the 'RubberWhale' sequence of the Middlebury optical-flow dataset",
    "cv_baboon": "the classic 'Mandrill' test image, USC-SIPI image database no. 4.2.03 (identified visually)",
}
# Original sources found for three OpenCV sample images (others: not documented)
CV_INFO = {
    "graf1": ("K. Mikolajczyk et al., Visual Geometry Group, University of Oxford",
              "NOT STATED on the dataset page (research benchmark); OpenCV repository licence Apache-2.0",
              "https://www.robots.ox.ac.uk/~vgg/data/affine/"),
    "rubberwhale1": ("S. Baker, D. Scharstein, J.P. Lewis, S. Roth, M.J. Black, R. Szeliski (Middlebury flow dataset)",
                     "NOT STATED on the dataset page ('freely available'); OpenCV repository licence Apache-2.0",
                     "https://vision.middlebury.edu/flow/data/"),
    "baboon": ("USC Signal and Image Processing Institute (USC-SIPI) image database; original photographer unknown",
               "UNKNOWN: USC-SIPI states it does not own the copyright of most images and that the status of many is unknown (research use)",
               "https://sipi.usc.edu/database/"),
}

# id, raw file, category, observed degradation / content, split
SOURCES = [
    # ---- real degraded images (no clean reference available)
    ("U01", "user/U01.jpg", "real", "night terrace: very dark background, bright point lamps (high dynamic range)", "dev"),
    ("U02", "user/U02.jpg", "real", "through windshield: bright sunlit scene over dark dashboard (uneven illumination), glare", "dev"),
    ("U04", "user/U04.jpg", "real", "dusk under storm cloud: under-exposed, compressed dark histogram", "test"),
    ("U06", "user/U06.jpg", "real", "overcast street: flat lighting, low contrast", "dev"),
    ("U08", "user/U08.jpg", "real", "sidewalk at dusk: strong light-to-shadow gradient, low light", "dev"),
    ("U09", "user/U09.jpg", "real", "through dirty windshield: dark lower half, haze/dirt on glass", "test"),
    ("U11", "user/U11.jpg", "real", "night cafe table: low light, sensor noise, lamp glare", "test"),
    ("sk_page", "public/sk_page.png", "real", "scanned page with uneven illumination (shading)", "test"),
    ("sk_moon", "public/sk_moon.png", "real", "lunar surface, very low contrast (narrow intensity range)", "dev"),
    ("cv_sudoku", "public/cv_sudoku.png", "real", "photographed newspaper puzzle, uneven illumination", "dev"),
    # ---- clean references (synthetic degradations are generated from these)
    ("U03", "user/U03.jpg", "reference", "cafe interior, well exposed", "dev"),
    ("U05", "user/U05.jpg", "reference", "residential buildings in daylight", "dev"),
    ("U07", "user/U07.jpg", "reference", "university amphitheatre, daylight", "test"),
    ("U10", "user/U10.jpg", "reference", "mosque facade, daylight", "test"),
    ("sk_camera", "public/sk_camera.png", "reference", "cameraman", "dev"),
    ("sk_coffee", "public/sk_coffee.png", "reference", "coffee cup", "test"),
    ("sk_chelsea", "public/sk_chelsea.png", "reference", "cat (fine texture)", "dev"),
    ("sk_rocket", "public/sk_rocket.png", "reference", "rocket on launch pad, outdoor", "dev"),
    ("sk_coins", "public/sk_coins.png", "reference", "coins (many small objects)", "dev"),
    ("sk_brick", "public/sk_brick.png", "reference", "brick wall texture", "dev"),
    ("cv_building", "public/cv_building.png", "reference", "building facade", "test"),
    ("cv_home", "public/cv_home.png", "reference", "indoor home scene", "dev"),
    ("cv_fruits", "public/cv_fruits.png", "reference", "fruits, smooth regions", "dev"),
    ("cv_baboon", "public/cv_baboon.png", "reference", "baboon, high-frequency fur", "dev"),
    ("cv_board", "public/cv_board.png", "reference", "circuit board (industrial-like detail)", "dev"),
    ("cv_aero1", "public/cv_aero1.png", "reference", "aerial view of a town", "dev"),
    ("cv_graf1", "public/cv_graf1.png", "reference", "graffiti wall, outdoor", "test"),
    ("cv_butterfly", "public/cv_butterfly.png", "reference", "butterfly", "dev"),
    ("cv_rubberwhale1", "public/cv_rubberwhale1.png", "reference", "toys scene, indoor", "dev"),
    ("cv_smarties", "public/cv_smarties.png", "reference", "candies on a table", "test"),
]


def provenance(sid, raw):
    if sid.startswith("U"):
        return TEAM, "-", TEAM_AUTHOR, TEAM_LIC
    name = sid.split("_", 1)[1]
    if sid.startswith("sk_"):
        author, lic, url = SK_INFO[name]
        return SK, url, author, lic
    dist = f"https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{name}.{'png' if name in ('graf1', 'sudoku', 'rubberwhale1', 'smarties') else 'jpg'}"
    if name in CV_INFO:
        author, lic, orig = CV_INFO[name]
        return CV, f"{dist} (original: {orig})", author, lic
    return CV, dist, CV_AUTH, CV_LIC


def dhash(gray, size=8):
    """Difference hash: 64 bits describing coarse gradients (robust to resizing)."""
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA).astype(int)
    return (small[:, 1:] > small[:, :-1]).ravel()


def resize_max(img, max_side=MAX_SIDE):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def main():
    for d in ("sources", "clean", "real", "degraded"):
        os.makedirs(os.path.join("data", d), exist_ok=True)
    manifest, deg_rows, hashes = [], [], {}
    for sid, raw, cat, notes, split in SOURCES:
        img = cv2.imread(os.path.join("data", "raw", raw), cv2.IMREAD_COLOR)
        assert img is not None, raw
        img = resize_max(img)
        cv2.imwrite(f"data/sources/{sid}.png", img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hashes[sid] = dhash(gray)
        folder = "clean" if cat == "reference" else "real"
        cv2.imwrite(f"data/{folder}/{sid}.png", gray)
        src, url, author, lic = provenance(sid, raw)
        degs = "; ".join(DEGRADATIONS) if cat == "reference" else "none (real degradation)"
        manifest.append({"id": sid, "filename": f"data/sources/{sid}.png", "raw_file": f"data/raw/{raw}",
                         "source": src, "original_url": url, "author": author, "license": lic,
                         "provenance_evidence": EVIDENCE.get(sid, "team statement: all 11 photos taken by Mohammad Nofal" if sid.startswith("U") else
                                                             "OpenCV repository (no image-specific documentation found)"),
                         "category": cat, "observed_content_or_degradation": notes, "split": split,
                         "synthetic_degradations": degs, "height": gray.shape[0], "width": gray.shape[1]})
        if cat == "reference":
            for name in DEGRADATIONS:
                seed = zlib.crc32(f"{sid}:{name}".encode())      # fixed per (image, degradation)
                g = degrade(gray, name, seed)
                assert g.shape == gray.shape and g.dtype == gray.dtype
                cv2.imwrite(f"data/degraded/{sid}__{name}.png", g)
                deg_rows.append({"id": sid, "degradation": name, "parameters": DEGRADATION_PARAMS[name],
                                 "true_problems": "+".join(sorted(DEGRADATION_LABELS[name])),
                                 "seed": seed, "split": split, "file": f"data/degraded/{sid}__{name}.png"})
    with open("data/manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    with open("data/degradations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(deg_rows[0]))
        w.writeheader()
        w.writerows(deg_rows)
    # ---- duplicate check (exact and near-duplicate by 64-bit difference hash)
    ids_ = list(hashes)
    pairs = []
    for i in range(len(ids_)):
        for j in range(i + 1, len(ids_)):
            d = int(np.sum(hashes[ids_[i]] != hashes[ids_[j]]))
            pairs.append((d, ids_[i], ids_[j]))
    pairs.sort()
    with open("data/duplicate_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hamming_distance_of_64bit_dhash", "image_a", "image_b"])
        w.writerows(pairs[:15])
    n_test = sum(r["split"] == "test" for r in manifest)
    print(f"{len(manifest)} sources ({n_test} test), {len(deg_rows)} synthetic degraded images; "
          f"closest pair dHash distance = {pairs[0][0]} ({pairs[0][1]}, {pairs[0][2]}); "
          "0-5 would indicate a near duplicate")


if __name__ == "__main__":
    main()
