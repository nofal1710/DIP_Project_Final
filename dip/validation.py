"""Input validation shared by all modules (clear error messages for the GUI / CLI)."""
import numpy as np


class ImageError(ValueError):
    """Raised for images or parameters that the algorithms cannot process."""


def as_gray_uint8(img, name="image"):
    """Return `img` as a 2-D uint8 array or raise ImageError.

    Accepts 2-D uint8 arrays, and 3-D arrays with one channel.  Colour images must be
    converted by the caller (the pipeline processes the Y channel of YCrCb)."""
    if img is None:
        raise ImageError(f"{name} is missing (could not be read?)")
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim != 2:
        raise ImageError(f"{name} must be a 2-D grayscale image, got shape {a.shape}")
    if a.size == 0:
        raise ImageError(f"{name} is empty")
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating) and np.nanmax(a) <= 1.0 and np.nanmin(a) >= 0.0:
            a = np.round(a * 255.0)
        a = np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8)
    return a


def as_float_image(img, name="image"):
    a = np.asarray(img, dtype=np.float64)
    if a.ndim != 2 or a.size == 0:
        raise ImageError(f"{name} must be a non-empty 2-D array, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ImageError(f"{name} contains NaN or infinite values")
    return a


def check_odd_size(size, name="kernel size", minimum=1):
    if int(size) != size or size < minimum or size % 2 == 0:
        raise ImageError(f"{name} must be an odd integer >= {minimum}, got {size}")
    return int(size)


def check_positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ImageError(f"{name} must be > 0, got {value}")
    return float(value)


def check_same_shape(a, b):
    if np.shape(a) != np.shape(b):
        raise ImageError(f"reference and image must have the same size: {np.shape(a)} vs {np.shape(b)}")
