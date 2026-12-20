"""Controlled degradation models (applied to clean 8-bit grayscale references).

All functions take/return float64 images in [0, 255] except where noted and use an
explicit numpy Generator so every degradation is reproducible from its seed.
"""
import numpy as np

from .spatial import convolve2d, gaussian_kernel


def clip8(img):
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def gaussian_noise(img, sigma, rng):
    """Additive white Gaussian noise  g = f + n,  n ~ N(0, sigma^2)."""
    return img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)


def salt_pepper(img, density, rng):
    """Impulse noise: a fraction `density` of pixels set to 0 or 255 (equal prob.)."""
    out = img.astype(np.float64).copy()
    u = rng.random(img.shape)
    out[u < density / 2] = 0
    out[(u >= density / 2) & (u < density)] = 255
    return out


def illumination_field(shape, low=0.25, high=1.0, angle_deg=35.0, rng=None):
    """Smooth multiplicative illumination i(x,y) in [low, high].

    Mix of a linear ramp (light coming from one side) and a radial fall-off
    (vignetting / local light source), so it is NOT a single global gain.
    """
    h, w = shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    x /= w - 1
    y /= h - 1
    a = np.deg2rad(angle_deg)
    ramp = x * np.cos(a) + y * np.sin(a)
    ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min())
    cx, cy = (0.8, 0.2) if rng is None else rng.uniform(0.2, 0.8, 2)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    radial = 1 - r / r.max()
    field = 0.6 * ramp + 0.4 * radial
    field = (field - field.min()) / (field.max() - field.min())
    return low + (high - low) * field


def uneven_illumination(img, rng, low=0.25):
    return img.astype(np.float64) * illumination_field(img.shape, low=low, rng=rng)


def low_contrast(img, out_min=70, out_max=150):
    """Linear compression of [0,255] into [out_min,out_max]."""
    return out_min + img.astype(np.float64) * (out_max - out_min) / 255.0


def low_light(img, gamma=2.2, gain=0.7):
    """Under-exposure model: g = 255*gain*(f/255)^gamma (gamma>1 darkens)."""
    return 255.0 * gain * (img.astype(np.float64) / 255.0) ** gamma


def gaussian_blur(img, sigma):
    k = gaussian_kernel(sigma)
    return convolve2d(img.astype(np.float64), k, boundary="reflect")


def motion_blur(img, length, angle_deg):
    """Linear camera/object motion: convolution with a line PSF (see restoration.motion_psf)."""
    from .restoration import motion_psf
    return convolve2d(img.astype(np.float64), motion_psf(length, angle_deg), boundary="reflect")


def overexposure(img, gamma=0.5, gain=1.2):
    """Over-exposure model: g = min(255, 255*gain*(f/255)^gamma).  gamma<1 lifts the
    tones and gain>1 pushes the highlights into clipping (information is LOST there)."""
    return np.minimum(255.0, 255.0 * gain * (img.astype(np.float64) / 255.0) ** gamma)


# name -> function(img, rng) ; the controlled degradation catalogue
DEGRADATIONS = {
    "gauss15": lambda f, r: gaussian_noise(f, 15, r),
    "gauss30": lambda f, r: gaussian_noise(f, 30, r),
    "sp05": lambda f, r: salt_pepper(f, 0.05, r),
    "sp15": lambda f, r: salt_pepper(f, 0.15, r),
    "uneven": lambda f, r: uneven_illumination(f, r, low=0.2),
    "lowcontrast": lambda f, r: low_contrast(f),
    "lowlight": lambda f, r: low_light(f),
    "blur2": lambda f, r: gaussian_blur(f, 2.0),
    # realistic combinations (night photo = dark + sensor noise, etc.)
    "combo_lowlight_noise": lambda f, r: gaussian_noise(low_light(f), 8, r),
    "combo_uneven_sp": lambda f, r: salt_pepper(clip8(uneven_illumination(f, r, low=0.25)), 0.05, r),
    "combo_uneven_noise_blur": lambda f, r: gaussian_noise(
        gaussian_blur(uneven_illumination(f, r, low=0.25), 1.2), 10, r),
    # ---- added in v2 (needed to test motion-blur / over-exposure detection and Wiener
    #      restoration under noise); the 11 original degradations are unchanged
    "motion15": lambda f, r: motion_blur(f, 15, 30),
    "overexposure": lambda f, r: overexposure(f),
    "combo_blur_noise": lambda f, r: gaussian_noise(gaussian_blur(f, 2.0), 5, r),
}

# human-readable parameters (written to data/degradations.csv)
DEGRADATION_PARAMS = {
    "gauss15": "additive Gaussian noise, mean 0, sigma 15",
    "gauss30": "additive Gaussian noise, mean 0, sigma 30",
    "sp05": "salt-and-pepper, density 0.05 (half 0, half 255)",
    "sp15": "salt-and-pepper, density 0.15",
    "uneven": "multiplicative field 0.6*ramp(35 deg)+0.4*radial(random centre), range [0.2, 1]",
    "lowcontrast": "linear range compression to [70, 150]",
    "lowlight": "g = 255*0.7*(f/255)^2.2",
    "blur2": "Gaussian PSF, sigma 2.0 (kernel 13x13), reflect boundary",
    "combo_lowlight_noise": "lowlight, then Gaussian noise sigma 8",
    "combo_uneven_sp": "uneven field range [0.25, 1], then salt-and-pepper 0.05",
    "combo_uneven_noise_blur": "uneven [0.25, 1], Gaussian blur sigma 1.2, Gaussian noise sigma 10",
    "motion15": "linear motion PSF, length 15 px, angle 30 deg, reflect boundary",
    "overexposure": "g = min(255, 255*1.2*(f/255)^0.5) (highlights clipped)",
    "combo_blur_noise": "Gaussian blur sigma 2.0, then Gaussian noise sigma 5",
}

# ground-truth problems contained in each degradation (used to score the detector)
DEGRADATION_LABELS = {
    "gauss15": {"gaussian_noise"}, "gauss30": {"gaussian_noise"},
    "sp05": {"salt_pepper"}, "sp15": {"salt_pepper"},
    "uneven": {"uneven_illumination"}, "lowcontrast": {"low_contrast"},
    "lowlight": {"low_light"}, "blur2": {"gaussian_blur"},
    "combo_lowlight_noise": {"low_light", "gaussian_noise"},
    "combo_uneven_sp": {"uneven_illumination", "salt_pepper"},
    "combo_uneven_noise_blur": {"uneven_illumination", "gaussian_noise", "gaussian_blur"},
    "motion15": {"motion_blur"}, "overexposure": {"overexposure"},
    "combo_blur_noise": {"gaussian_blur", "gaussian_noise"},
}


def degrade(img, name, seed):
    rng = np.random.default_rng(seed)
    return clip8(DEGRADATIONS[name](img, rng))
