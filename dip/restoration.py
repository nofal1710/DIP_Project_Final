"""Image RESTORATION: degradation model, blur PSFs, blur estimation, Wiener deconvolution.

Enhancement vs restoration
--------------------------
Enhancement (gamma, HE, sharpening) makes an image look better by a subjective
criterion and needs no model of what happened to it.  Restoration tries to undo a
MODELLED degradation:

        g(x,y) = h(x,y) * f(x,y) + n(x,y)     <->     G = H F + N

where h is the point spread function (PSF).  If h is known, the Wiener filter gives the
minimum-mean-square-error estimate (Gonzalez & Woods, sec. 5.8):

        F_hat(u,v) = [ H*(u,v) / ( |H(u,v)|^2 + K ) ] G(u,v)

K approximates the noise-to-signal power ratio S_n/S_f.  K = 0 is the inverse filter
G/H, which explodes where |H| is near zero.  Information destroyed by blur (frequencies
where H = 0) and by clipping cannot be recovered by any filter.
"""
import numpy as np

from .spatial import _border_index, convolve2d, gaussian_filter, gaussian_kernel
from .validation import ImageError, check_positive


# --------------------------------------------------------------------------- PSFs
def gaussian_psf(sigma, size=None):
    """Gaussian PSF (out-of-focus / atmospheric blur), normalised to sum 1."""
    return gaussian_kernel(sigma, size)


def motion_psf(length, angle_deg, size=None):
    """Linear motion PSF: a line segment of `length` pixels at `angle_deg` degrees
    (counter-clockwise from the x axis, image y axis pointing down), normalised to sum 1.

    The segment is sampled every 0.05 px and each sample is split between its four
    neighbouring pixels (bilinear weights), so non-integer lengths/angles are smooth."""
    length = check_positive(length, "motion length")
    if size is None:
        size = int(np.ceil(length)) + 2
        size += 1 - size % 2
    c = size // 2
    k = np.zeros((size, size))
    a = np.deg2rad(angle_deg)
    for t in np.arange(-(length - 1) / 2, (length - 1) / 2 + 1e-9, 0.05):
        x = c + t * np.cos(a)
        y = c - t * np.sin(a)
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                if 0 <= y0 + dy < size and 0 <= x0 + dx < size:
                    k[y0 + dy, x0 + dx] += wx * wy
    if length <= 1:
        k[:] = 0
        k[c, c] = 1
    return k / k.sum()


def blur(img, psf, boundary="reflect"):
    """Apply the degradation h * f with our from-scratch convolution."""
    return convolve2d(img, psf, boundary)


# --------------------------------------------------------------------------- OTF / Wiener
def psf2otf(psf, shape):
    """Optical transfer function H(u,v) of a PSF for an image of `shape`.

    The PSF is zero-padded to `shape` and circularly shifted so that its centre sits
    at pixel (0,0); then H = DFT(padded PSF).  Without the shift, H would carry a
    linear phase and the restored image would be translated."""
    psf = np.asarray(psf, dtype=np.float64)
    P, Q = shape
    m, n = psf.shape
    if m > P or n > Q:
        raise ImageError("PSF is larger than the image")
    big = np.zeros((P, Q))
    big[:m, :n] = psf
    big = np.roll(big, (-(m // 2), -(n // 2)), axis=(0, 1))
    return np.fft.fft2(big)


def _pad_reflect(f, margin):
    M, N = f.shape
    ri = _border_index(M, margin, margin, "reflect")
    ci = _border_index(N, margin, margin, "reflect")
    return f[np.ix_(ri, ci)]


def wiener_deconvolve(img, psf, K=0.01, margin=None, return_details=False):
    """Wiener deconvolution with a constant noise-to-signal ratio K (FFT based).

    The image is reflect-padded by `margin` pixels (default: 2 x PSF size) before the
    FFT, so the periodic DFT does not see a hard jump at the borders (main source of
    boundary ringing), then cropped back."""
    f = np.asarray(img, dtype=np.float64)
    if f.ndim != 2 or f.size == 0:
        raise ImageError("wiener_deconvolve expects a 2-D image")
    if K < 0:
        raise ImageError("Wiener K must be >= 0")
    if margin is None:
        margin = 2 * max(psf.shape)
    margin = min(margin, max(f.shape) - 1) if min(f.shape) > 1 else 0
    gp = _pad_reflect(f, margin) if margin > 0 else f
    G = np.fft.fft2(gp)
    H = psf2otf(psf, gp.shape)
    H2 = np.abs(H) ** 2
    W = np.conj(H) / (H2 + K) if K > 0 else np.where(H2 > 1e-12, 1.0 / np.where(H2 > 1e-12, H, 1), 0)
    out = np.real(np.fft.ifft2(W * G))
    if margin > 0:
        out = out[margin:-margin, margin:-margin]
    if return_details:
        return out, {"H": np.fft.fftshift(H), "W": np.fft.fftshift(W)}
    return out


def inverse_filter(img, psf, threshold=0.05):
    """Pseudo-inverse filter G/H, set to 0 where |H| < threshold (shows why K is needed)."""
    f = np.asarray(img, dtype=np.float64)
    m = 2 * max(psf.shape)
    gp = _pad_reflect(f, m)
    H = psf2otf(psf, gp.shape)
    W = np.where(np.abs(H) >= threshold, 1.0 / np.where(np.abs(H) >= threshold, H, 1), 0)
    return np.real(np.fft.ifft2(W * np.fft.fft2(gp)))[m:-m, m:-m]


def wiener_K_from_noise(noise_sigma, img, scale=1.0, k_min=1e-3):
    """K ~ S_n / S_f = noise variance / signal variance (white-spectrum approximation).
    k_min keeps some regularisation for 8-bit quantisation noise even when sigma ~ 0."""
    var_f = max(float(np.var(img)) - noise_sigma ** 2, 1.0)
    return max(scale * noise_sigma ** 2 / var_f, k_min)


# --------------------------------------------------------------------------- blur estimation
def variance_of_laplacian(img):
    """Classical focus measure: variance of the Laplacian response (low = blurry).
    Depends on scene content, so it is only used as a descriptor."""
    from .spatial import laplacian_kernel
    return float(np.var(convolve2d(np.asarray(img, dtype=np.float64), laplacian_kernel(4))))


def _gradients(f):
    gx = np.zeros_like(f)
    gy = np.zeros_like(f)
    gx[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / 2
    gy[1:-1, :] = (f[2:, :] - f[:-2, :]) / 2
    return gx, gy


def estimate_gaussian_blur(img, sigma0=1.0, edge_fraction=0.02):
    """Estimate the Gaussian blur sigma with the re-blur gradient-ratio method
    (Zhuo & Sim, 2011).  For a step edge blurred by sigma the gradient peak is
    proportional to 1/sigma; after re-blurring with sigma0 it becomes 1/sqrt(sigma^2+sigma0^2):

        R = |grad f| / |grad (f * g_sigma0)| = sqrt(sigma^2 + sigma0^2) / sigma
        sigma = sigma0 / sqrt(R^2 - 1)

    Evaluated on the strongest `edge_fraction` of gradient pixels; median over edges."""
    f = np.asarray(img, dtype=np.float64)
    if min(f.shape) < 8 or np.ptp(f) < 1:
        return 0.0
    gx, gy = _gradients(f)
    g1 = np.hypot(gx, gy)
    rx, ry = _gradients(gaussian_filter(f, sigma0))
    g2 = np.hypot(rx, ry)
    border = 4
    inner = np.zeros(f.shape, bool)
    inner[border:-border, border:-border] = True
    thr = np.quantile(g1[inner], 1 - edge_fraction)
    mask = inner & (g1 >= thr) & (g1 > 2.0) & (g2 > 1e-6)
    if mask.sum() < 20:
        return 0.0
    R = g1[mask] / g2[mask]
    R = R[R > 1.0001]
    if R.size == 0:
        return 10.0
    return float(np.median(sigma0 / np.sqrt(R ** 2 - 1)))


def directional_energy(img, step_deg=5):
    """E(theta) = mean( (d f / d direction theta)^2 ).  Motion blur along theta
    removes detail along theta, so E is minimal at the motion direction."""
    f = np.asarray(img, dtype=np.float64)
    gx, gy = _gradients(f)
    gx, gy = gx[2:-2, 2:-2], gy[2:-2, 2:-2]
    thetas = np.arange(0, 180, step_deg)
    E = []
    for t in thetas:
        a = np.deg2rad(t)
        d = gx * np.cos(a) - gy * np.sin(a)        # image rows point down
        E.append(np.mean(d * d))
    return thetas, np.array(E)


def cepstrum(img):
    """Real cepstrum C = IDFT( log(1 + |DFT(f w)|) ), w = 2-D Hann window, centred.

    Convolution becomes addition in the log-spectrum: log|G| = log|H| + log|F|.  The
    |H| of a uniform motion blur of length L is a sinc with zeros every 1/L cycles along
    the motion direction; this periodic ripple becomes a strong NEGATIVE peak in the
    cepstrum at distance L from the origin, in the motion direction."""
    f = np.asarray(img, dtype=np.float64)
    w = np.outer(np.hanning(f.shape[0]), np.hanning(f.shape[1]))
    return np.fft.fftshift(np.real(np.fft.ifft2(np.log1p(np.abs(np.fft.fft2((f - f.mean()) * w))))))


def estimate_motion_blur(img, min_length=4, max_length=40):
    """Estimate (angle_deg, length, anisotropy, peak_strength) of a linear motion blur.

    angle, length : position of the global minimum of the cepstrum inside the ring
                    min_length <= r <= max_length (angle counter-clockwise from x axis,
                    folded to [0, 180)); length is calibrated in Exp 8 (bias ~ +1 px).
    peak_strength : how far that minimum is below the ring's mean, in standard deviations
                    (a deep isolated minimum = periodic spectral zeros = motion blur).
    anisotropy    : E_min/E_max of the directional gradient energy (see directional_energy).
    (v2: the first version searched the cepstrum only along the gradient-energy angle; its
    angle error was 6.4 deg on dev, the 2-D search gives 0.3 deg, see Exp 8.)"""
    f = np.asarray(img, dtype=np.float64)
    if min(f.shape) < 2 * max_length + 3:
        return 0.0, 0.0, 1.0, 0.0
    thetas, E = directional_energy(f)
    aniso = float(E.min() / max(E.max(), 1e-12))
    C = cepstrum(f)
    cy, cx = C.shape[0] // 2, C.shape[1] // 2
    R = max_length
    win = C[cy - R:cy + R + 1, cx - R:cx + R + 1]
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    r = np.hypot(xx, yy)
    ring = (r >= min_length) & (r <= max_length)
    vals = np.where(ring, win, np.inf)
    iy, ix = np.unravel_index(np.argmin(vals), vals.shape)
    dy, dx = yy[iy, ix], xx[iy, ix]
    angle = float(np.degrees(np.arctan2(-dy, dx)) % 180.0)
    length = float(np.hypot(dx, dy))
    ring_vals = win[ring]
    peak = float((ring_vals.mean() - win[iy, ix]) / (ring_vals.std() + 1e-12))
    return angle, length, aniso, peak
