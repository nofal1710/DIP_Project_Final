"""Image quality metrics.

Full-reference (need a clean reference f and a processed image g, both 8-bit):
    MSE  = 1/(MN) sum (f - g)^2                       (from scratch)
    PSNR = 10 log10(255^2 / MSE)  [dB]                 (from scratch)
    SSIM : structural similarity (Wang et al. 2004), skimage implementation,
           Gaussian window sigma=1.5, data_range=255.
No-reference descriptors (used for real images without a clean reference):
    mean brightness, RMS contrast, entropy, estimated noise sigma, edge strength.
"""
import numpy as np
from skimage.metrics import structural_similarity

from .spatial import convolve2d, sobel_magnitude
from .validation import check_same_shape


def mse(ref, img):
    check_same_shape(ref, img)
    d = ref.astype(np.float64) - img.astype(np.float64)
    return float(np.mean(d * d))


def psnr(ref, img, peak=255.0):
    m = mse(ref, img)
    return float("inf") if m == 0 else float(10 * np.log10(peak ** 2 / m))


def ssim(ref, img):
    check_same_shape(ref, img)
    return float(structural_similarity(ref, img, data_range=255,
                                       gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


def full_reference(ref, img):
    return {"MSE": mse(ref, img), "PSNR": psnr(ref, img), "SSIM": ssim(ref, img)}


def entropy(img):
    p = np.bincount(img.ravel(), minlength=256) / img.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def estimate_noise_sigma(img):
    """Immerkaer (1996) fast noise variance estimation:
    sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |I * N|, N = Laplacian-difference mask."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    r = convolve2d(img.astype(np.float64), k, boundary="reflect")[1:-1, 1:-1]
    h, w = img.shape
    return float(np.sqrt(np.pi / 2) * np.abs(r).sum() / (6 * (w - 2) * (h - 2)))


def impulse_fraction(img):
    """Fraction of pixels at exactly 0 or 255 that differ strongly from their 3x3
    median: a simple salt-and-pepper detector."""
    from .spatial import median_filter
    med = median_filter(img, 3)
    extreme = (img == 0) | (img == 255)
    return float((extreme & (np.abs(img.astype(np.float64) - med) > 60)).mean())


def no_reference(img):
    return {
        "mean": float(img.mean()),
        "rms_contrast": float(img.std()),
        "entropy": entropy(img),
        "noise_sigma": estimate_noise_sigma(img),
        "edge_strength": float(sobel_magnitude(img).mean()),
        "clipped_dark_%": float(100 * (img <= 5).mean()),
        "clipped_bright_%": float(100 * (img >= 250).mean()),
    }


def edge_preservation(ref, img):
    """Pearson correlation between Sobel gradient magnitudes of reference and result
    (1 = edges kept exactly, lower = edges blurred or spurious edges added)."""
    a = sobel_magnitude(ref).ravel()
    b = sobel_magnitude(img).ravel()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b) + 1e-12))
