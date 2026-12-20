"""Spatial-domain filtering implemented FROM SCRATCH with NumPy.

Nothing in this file calls OpenCV / SciPy filtering.  OpenCV is only used in
tests/ and experiments/ to check that these results match cv2.filter2D,
cv2.blur, cv2.GaussianBlur and cv2.medianBlur.

Boundary handling (explicit, see `pad_image`):
    zero       : 0 0 0 | a b c d | 0 0 0          (cv2.BORDER_CONSTANT, value 0)
    replicate  : a a a | a b c d | d d d          (cv2.BORDER_REPLICATE)
    reflect    : d c b | a b c d | c b a          (cv2.BORDER_REFLECT_101, OpenCV default)
    symmetric  : c b a | a b c d | d c b          (cv2.BORDER_REFLECT)
    wrap       : b c d | a b c d | a b c          (cv2.BORDER_WRAP, = periodic like the DFT)
"""
import numpy as np

from .validation import ImageError, check_odd_size, check_positive

BOUNDARY_MODES = ("zero", "replicate", "reflect", "symmetric", "wrap")


# --------------------------------------------------------------------------- padding
def _border_index(n, pad_before, pad_after, mode):
    """Return the source index for every position of a padded 1-D axis."""
    idx = np.arange(-pad_before, n + pad_after)
    if mode == "replicate":
        return np.clip(idx, 0, n - 1)
    if mode == "wrap":
        return np.mod(idx, n)
    if mode == "reflect":          # reflect about the edge pixel (edge not repeated)
        if n == 1:
            return np.zeros_like(idx)
        period = 2 * (n - 1)
        idx = np.mod(idx, period)
        return np.where(idx >= n, period - idx, idx)
    if mode == "symmetric":        # reflect including the edge pixel (edge repeated)
        period = 2 * n
        idx = np.mod(idx, period)
        return np.where(idx >= n, period - 1 - idx, idx)
    raise ValueError(f"unknown boundary mode {mode!r}")


def pad_image(img, pad_r, pad_c, mode="reflect"):
    """Pad a 2-D image by pad_r rows (top & bottom) and pad_c cols (left & right)."""
    if mode not in BOUNDARY_MODES:
        raise ImageError(f"boundary must be one of {BOUNDARY_MODES}, got {mode!r}")
    if pad_r < 0 or pad_c < 0:
        raise ImageError("padding must be >= 0")
    h, w = img.shape
    if mode == "zero":
        out = np.zeros((h + 2 * pad_r, w + 2 * pad_c), dtype=img.dtype)
        out[pad_r:pad_r + h, pad_c:pad_c + w] = img
        return out
    ri = _border_index(h, pad_r, pad_r, mode)
    ci = _border_index(w, pad_c, pad_c, mode)
    return img[np.ix_(ri, ci)]


# --------------------------------------------------------------------------- convolution
def convolve2d(img, kernel, boundary="reflect", correlate=False):
    """2-D convolution  g(x,y) = sum_s sum_t w(s,t) f(x-s, y-t).

    Implementation: pad the image once, then for every kernel coefficient add a
    shifted copy of the padded image weighted by that coefficient.  This is the
    textbook sum, vectorised over pixels instead of over kernel positions, so it
    runs in O(M*N*m*n) like the naive loop but ~100x faster in Python.

    correlate=True skips the 180-degree kernel flip (this is what cv2.filter2D does).
    Output has the same size as the input and dtype float64.
    """
    img = np.asarray(img, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    if img.ndim != 2 or img.size == 0:
        raise ImageError(f"convolve2d expects a non-empty 2-D image, got shape {img.shape}")
    if k.ndim != 2 or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0:
        raise ImageError(f"kernel must be 2-D with odd sizes, got shape {k.shape}")
    if not np.all(np.isfinite(k)):
        raise ImageError("kernel contains NaN or infinite values")
    if not correlate:
        k = k[::-1, ::-1]                     # rotate 180 degrees -> true convolution
    m, n = k.shape
    a, b = m // 2, n // 2
    padded = pad_image(img, a, b, boundary)
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float64)
    for s in range(m):
        for t in range(n):
            if k[s, t] != 0.0:
                out += k[s, t] * padded[s:s + h, t:t + w]
    return out


def convolve2d_naive(img, kernel, boundary="reflect", correlate=False):
    """Pixel-by-pixel double loop version (slow) used to validate convolve2d and to
    produce small hand-traceable examples for the oral defence."""
    img = np.asarray(img, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    if not correlate:
        k = k[::-1, ::-1]
    m, n = k.shape
    a, b = m // 2, n // 2
    padded = pad_image(img, a, b, boundary)
    out = np.zeros_like(img)
    for x in range(img.shape[0]):
        for y in range(img.shape[1]):
            out[x, y] = np.sum(k * padded[x:x + m, y:y + n])
    return out


# --------------------------------------------------------------------------- kernels
def box_kernel(size):
    """Normalised averaging kernel (all weights 1/size^2, sum = 1)."""
    size = check_odd_size(size)
    return np.full((size, size), 1.0 / (size * size))


def gaussian_kernel(sigma, size=None):
    """Sampled, normalised 2-D Gaussian.  Default size = 2*ceil(3*sigma)+1 (covers +-3 sigma)."""
    sigma = check_positive(sigma, "Gaussian sigma")
    if size is None:
        size = int(2 * np.ceil(3 * sigma) + 1)
    size = check_odd_size(size, "Gaussian kernel size")
    r = size // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    g1 = np.exp(-(x ** 2) / (2 * sigma ** 2))
    g = np.outer(g1, g1)
    return g / g.sum()


def laplacian_kernel(kind=4):
    """Discrete Laplacian (centre negative).  kind=4 uses N4, kind=8 uses N8."""
    if kind not in (4, 8):
        raise ImageError("Laplacian kind must be 4 or 8")
    if kind == 4:
        return np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T


# --------------------------------------------------------------------------- filters
def mean_filter(img, size=3, boundary="reflect"):
    return convolve2d(img, box_kernel(size), boundary)


def gaussian_filter(img, sigma=1.0, size=None, boundary="reflect"):
    return convolve2d(img, gaussian_kernel(sigma, size), boundary)


def median_filter(img, size=3, boundary="reflect"):
    """Order-statistic filter: each output pixel = median of its size x size neighbourhood.
    Neighbourhoods are gathered with a strided view of the padded image (no copy)."""
    img = np.asarray(img, dtype=np.float64)
    size = check_odd_size(size, "median kernel size")
    if img.ndim != 2 or img.size == 0:
        raise ImageError(f"median_filter expects a non-empty 2-D image, got shape {img.shape}")
    r = size // 2
    padded = pad_image(img, r, r, boundary)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.median(windows, axis=(-2, -1))


def laplacian_sharpen(img, c=1.0, kind=4, boundary="reflect"):
    """g = f - c * lap(f)   (minus because the kernel centre is negative)."""
    img = np.asarray(img, dtype=np.float64)
    return img - c * convolve2d(img, laplacian_kernel(kind), boundary)


def unsharp_mask(img, sigma=1.0, amount=1.0, boundary="reflect"):
    """g = f + k * (f - blur(f)).  amount=k; k>1 is high-boost filtering."""
    img = np.asarray(img, dtype=np.float64)
    return img + amount * (img - gaussian_filter(img, sigma, boundary=boundary))


def sobel_magnitude(img, boundary="reflect"):
    gx = convolve2d(img, SOBEL_X, boundary, correlate=True)
    gy = convolve2d(img, SOBEL_Y, boundary, correlate=True)
    return np.hypot(gx, gy)


def local_mean_var(img, size=7, boundary="reflect"):
    """Local mean m_L and variance s_L^2 over a size x size window (box kernel)."""
    img = np.asarray(img, dtype=np.float64)
    m = convolve2d(img, box_kernel(size), boundary)
    m2 = convolve2d(img * img, box_kernel(size), boundary)
    return m, np.maximum(m2 - m * m, 0.0)


def adaptive_local_noise_filter(img, noise_sigma, size=7, boundary="reflect"):
    """Adaptive, local noise-reduction filter (Gonzalez & Woods, sec. 5.3):

        f_hat(x,y) = g(x,y) - (s_eta^2 / s_L^2) * [ g(x,y) - m_L(x,y) ]

    s_eta^2 = noise variance (estimated), m_L and s_L^2 = local mean / variance.
    * flat region  (s_L^2 ~ s_eta^2): output -> local mean (strong smoothing)
    * edge / detail (s_L^2 >> s_eta^2): output -> g (edge kept)
    The ratio is clipped to [0, 1] as the book recommends (s_eta^2 > s_L^2 is possible
    because both are estimates)."""
    img = np.asarray(img, dtype=np.float64)
    noise_var = float(noise_sigma) ** 2
    m, v = local_mean_var(img, size, boundary)
    ratio = np.clip(noise_var / np.maximum(v, 1e-12), 0.0, 1.0)
    return img - ratio * (img - m)
