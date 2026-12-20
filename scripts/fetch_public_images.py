"""Fetch the public (non-team) source images used in the dataset.

Provenance
----------
* scikit-image bundled test images (BSD-3 licence, shipped inside the
  scikit-image package, no download needed): camera, coffee, chelsea, rocket,
  coins, brick, page, moon.
* OpenCV sample images (Apache-2.0 licence) from
  https://github.com/opencv/opencv/tree/4.x/samples/data

Run from the project root:
    python scripts/fetch_public_images.py
Images are written to data/raw/public/.
"""
import os
import urllib.request

import cv2
import numpy as np
from skimage import data as skdata

OUT = os.path.join("data", "raw", "public")
OPENCV_BASE = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"

SKIMAGE_IMAGES = ["camera", "coffee", "chelsea", "rocket", "coins", "brick", "page", "moon"]
OPENCV_IMAGES = ["building.jpg", "home.jpg", "fruits.jpg", "baboon.jpg", "board.jpg",
                 "aero1.jpg", "graf1.png", "butterfly.jpg", "sudoku.png", "rubberwhale1.png",
                 "smarties.png"]


def save_rgb_or_gray(path, img):
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in SKIMAGE_IMAGES:
        img = getattr(skdata, name)()
        save_rgb_or_gray(os.path.join(OUT, f"sk_{name}.png"), np.asarray(img))
        print("skimage", name, img.shape)
    for fname in OPENCV_IMAGES:
        dst = os.path.join(OUT, "cv_" + os.path.splitext(fname)[0] + ".png")
        tmp = dst + ".download"
        urllib.request.urlretrieve(OPENCV_BASE + fname, tmp)
        img = cv2.imread(tmp, cv2.IMREAD_COLOR)
        cv2.imwrite(dst, img)
        os.remove(tmp)
        print("opencv", fname, img.shape)


if __name__ == "__main__":
    main()
