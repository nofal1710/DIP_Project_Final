"""Frequency-domain filtering with the FFT (numpy.fft).

Procedure (Gonzalez & Woods, sec. 4.7):
  1. pad f(x,y) (MxN) to P x Q = 2M x 2N to avoid wrap-around error
  2. F(u,v) = DFT(f), centred with fftshift
  3. G(u,v) = H(u,v) F(u,v)     (H is real and symmetric -> zero-phase filter)
  4. g = real(IDFT(G)), crop the top-left M x N region
"""
import time

import numpy as np

from .spatial import _border_index
from .validation import ImageError, check_positive

FILTER_KINDS = ("ideal", "butterworth", "gaussian")


def log_magnitude_spectrum(img):
    """Centred log magnitude  log(1+|F(u,v)|), scaled to 0..255 for display."""
    F = np.fft.fftshift(np.fft.fft2(np.asarray(img, dtype=np.float64)))
    s = np.log1p(np.abs(F))
    peak = s.max()
    if peak <= 0:                       # all-black image: F = 0 everywhere
        return np.zeros(s.shape, np.uint8)
    return (255 * s / peak).astype(np.uint8)


def distance_grid(P, Q):
    """D(u,v): distance of each frequency sample from the centre of the P x Q spectrum.

    The centre is (P//2, Q//2) for both even and odd sizes: this is exactly where
    np.fft.fftshift puts the zero frequency (e.g. P=5 -> index 2, P=6 -> index 3)."""
    u = np.arange(P) - P // 2
    v = np.arange(Q) - Q // 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2)


def lowpass_transfer(shape, kind, d0, order=2):
    """H_LP(u,v) for the ideal, Butterworth (order n) and Gaussian low-pass filters."""
    if kind not in FILTER_KINDS:
        raise ImageError(f"filter kind must be one of {FILTER_KINDS}, got {kind!r}")
    d0 = check_positive(d0, "cut-off D0")
    if kind == "butterworth" and order <= 0:
        raise ImageError("Butterworth order must be > 0")
    D = distance_grid(*shape)
    if kind == "ideal":
        return (D <= d0).astype(np.float64)
    if kind == "butterworth":
        return 1.0 / (1.0 + (D / d0) ** (2 * order))
    if kind == "gaussian":
        return np.exp(-(D ** 2) / (2.0 * d0 ** 2))
    raise ValueError(kind)


def highpass_transfer(shape, kind, d0, order=2):
    """H_HP = 1 - H_LP."""
    return 1.0 - lowpass_transfer(shape, kind, d0, order)


def apply_transfer(img, H_func, pad="reflect", return_details=False):
    """Filter `img` with a transfer function built by H_func((P,Q)).

    pad : "reflect" (default; reduces the dark-border artefact of zero padding),
          "zero" (textbook) or "none" (circular convolution, shows wrap-around).
    """
    f = np.asarray(img, dtype=np.float64)
    if f.ndim != 2 or f.size == 0:
        raise ImageError(f"frequency filtering expects a 2-D image, got shape {f.shape}")
    if pad not in ("reflect", "zero", "none"):
        raise ImageError(f"pad must be reflect, zero or none, got {pad!r}")
    M, N = f.shape
    if pad == "none":
        fp = f
    elif pad == "zero":
        # image in the top-left corner of a 2M x 2N array of zeros
        fp = np.zeros((2 * M, 2 * N))
        fp[:M, :N] = f
    else:
        # mirror the image to the bottom/right (no intensity jump at the border)
        ri = _border_index(M, 0, M, "reflect")
        ci = _border_index(N, 0, N, "reflect")
        fp = f[np.ix_(ri, ci)]
    F = np.fft.fftshift(np.fft.fft2(fp))
    H = H_func(fp.shape)
    G = H * F
    # H is real and symmetric about the centre, so the inverse DFT is real up to
    # rounding (imaginary part ~1e-12); np.real() discards that residue.
    g = np.real(np.fft.ifft2(np.fft.ifftshift(G)))[:M, :N]
    if return_details:
        return g, {"F": F, "H": H, "G": G, "padded": fp}
    return g


def freq_lowpass(img, kind="gaussian", d0=30, order=2, pad="reflect"):
    """d0 is given in frequency samples of the PADDED (2M x 2N) spectrum."""
    return apply_transfer(img, lambda s: lowpass_transfer(s, kind, d0, order), pad)


def freq_highpass(img, kind="gaussian", d0=30, order=2, pad="reflect"):
    return apply_transfer(img, lambda s: highpass_transfer(s, kind, d0, order), pad)


def high_frequency_emphasis(img, d0=40, k1=1.0, k2=0.6, kind="gaussian", pad="reflect"):
    """H = k1 + k2 * H_HP  : keeps the low frequencies (k1) and boosts edges (k2)."""
    return apply_transfer(img, lambda s: k1 + k2 * highpass_transfer(s, kind, d0), pad)


def homomorphic_filter(img, d0=30, gamma_l=0.5, gamma_h=1.5, c=1.0, pad="reflect"):
    """Illumination-reflectance model f = i * r.

    ln f = ln i + ln r ; illumination varies slowly (low freq), reflectance carries
    edges (high freq).  H = (gH - gL)[1 - exp(-c D^2 / D0^2)] + gL  with gL<1<gH
    attenuates illumination and amplifies reflectance.  Output rescaled to 0..255.
    """
    f = np.asarray(img, dtype=np.float64)
    z = np.log1p(f)

    def H(shape):
        D = distance_grid(*shape)
        return (gamma_h - gamma_l) * (1 - np.exp(-c * D ** 2 / d0 ** 2)) + gamma_l

    d0 = check_positive(d0, "homomorphic D0")
    s = apply_transfer(z, H, pad)
    g = np.expm1(s)
    lo, hi = np.percentile(g, [0.5, 99.5])
    if hi - lo < 1e-6:                  # constant image: nothing to correct
        return f.copy()
    return np.clip((g - lo) * 255.0 / (hi - lo), 0, 255)


def gaussian_sigma_to_d0(sigma_spatial, size):
    """Equivalent cut-off of a spatial Gaussian of std sigma for a spectrum of `size`
    samples: the DFT of exp(-x^2/2s^2) is exp(-u^2/2D0^2) with D0 = size/(2*pi*s)."""
    return size / (2 * np.pi * sigma_spatial)


def timed(fn, *args, repeat=3, **kw):
    best = np.inf
    out = None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn(*args, **kw)
        best = min(best, time.perf_counter() - t)
    return out, best
