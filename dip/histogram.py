"""Histogram processing implemented FROM SCRATCH with NumPy (8-bit, L = 256 levels)."""
import numpy as np

L = 256


def histogram(img):
    """h(r_k) = n_k : number of pixels with intensity k, k = 0..255."""
    img = np.asarray(img)
    if img.dtype != np.uint8:
        raise TypeError("histogram expects a uint8 image")
    return np.bincount(img.ravel(), minlength=L).astype(np.int64)


def normalized_histogram(img):
    """p(r_k) = n_k / (M*N)."""
    h = histogram(img)
    return h / h.sum()


def cdf(img):
    return np.cumsum(normalized_histogram(img))


def equalization_mapping(img, variant="opencv"):
    """Return the 256-entry look-up table T(r_k) for histogram equalisation.

    variant="textbook":  s_k = round( (L-1) * sum_{j<=k} p(r_j) )            (Gonzalez eq. 3-15)
    variant="opencv"  :  s_k = round( (L-1) * (cdf_k - cdf_min) / (N - cdf_min) )
                         i.e. the first occupied level is mapped to 0, so the output always
                         uses the full [0, 255] range.  This is the formula used by
                         cv2.equalizeHist, so results match OpenCV exactly.
    """
    h = histogram(img)
    n = h.sum()
    c = np.cumsum(h)                       # un-normalised CDF (pixel counts)
    if variant == "textbook":
        lut = np.round((L - 1) * c / n)
    elif variant == "opencv":
        first = np.flatnonzero(h)[0]
        cmin = h[first]
        if cmin == n:                      # constant image: nothing to equalise
            return np.full(L, first, dtype=np.uint8)
        lut = np.round((c - cmin) * (L - 1) / (n - cmin))
        lut[:first + 1] = 0
    else:
        raise ValueError(variant)
    return np.clip(lut, 0, L - 1).astype(np.uint8)


def equalize_hist(img, variant="opencv"):
    """Global histogram equalisation.  Returns (equalised image, look-up table)."""
    lut = equalization_mapping(img, variant)
    return lut[img], lut                    # apply T by array indexing


def histogram_stats(img):
    """Mean, std, min, max, percentiles, entropy and clipped fractions of an 8-bit image."""
    img = np.asarray(img)
    p = normalized_histogram(img)
    nz = p[p > 0]
    return {
        "mean": float(img.mean()),
        "std": float(img.std()),
        "min": int(img.min()),
        "max": int(img.max()),
        "p1": float(np.percentile(img, 1)),
        "p99": float(np.percentile(img, 99)),
        "entropy": float(-(nz * np.log2(nz)).sum()),
        "dark_frac": float((img < 30).mean()),
        "bright_frac": float((img > 225).mean()),
    }
