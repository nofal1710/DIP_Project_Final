"""Unit tests for the algorithms (run:  python -m pytest -q tests)."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dip import frequency as fq          # noqa: E402
from dip import intensity as it          # noqa: E402
from dip import restoration as rs        # noqa: E402
from dip import spatial as sp            # noqa: E402
from dip.analysis import connected_components, neighbours  # noqa: E402
from dip.degrade import degrade, gaussian_noise, salt_pepper  # noqa: E402
from dip.detect import analyze, detect, estimate_noise_sigma_flat  # noqa: E402
from dip.histogram import equalization_mapping, equalize_hist, histogram  # noqa: E402
from dip.metrics import full_reference, mse, psnr, ssim  # noqa: E402
from dip.validation import ImageError, as_gray_uint8  # noqa: E402

RNG = np.random.default_rng(7)
SPECIAL = {
    "black": np.zeros((32, 40), np.uint8),
    "white": np.full((32, 40), 255, np.uint8),
    "constant": np.full((33, 41), 117, np.uint8),
    "tiny": RNG.integers(0, 256, (2, 3)).astype(np.uint8),
    "single": np.array([[42]], np.uint8),
    "odd": RNG.integers(0, 256, (37, 51)).astype(np.uint8),
    "even": RNG.integers(0, 256, (36, 50)).astype(np.uint8),
}


def natural(h=96, w=128):
    """Smooth synthetic test scene (gradient + shapes), deterministic."""
    y, x = np.mgrid[0:h, 0:w]
    f = 60 + 0.8 * x + 0.4 * y
    f[20:60, 30:70] = 200
    cv2.circle(f, (95, 60), 18, 30, -1)
    return np.clip(f, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- histogram / HE
@pytest.mark.parametrize("name", list(SPECIAL))
def test_he_matches_opencv_on_special_images(name):
    img = SPECIAL[name]
    assert np.array_equal(equalize_hist(img)[0], cv2.equalizeHist(img))


def test_he_lut_is_monotonic_and_spans_range():
    img = natural()
    lut = equalization_mapping(img)
    assert np.all(np.diff(lut.astype(int)) >= 0)
    out = lut[img]
    assert out.min() == 0 and out.max() == 255


def test_he_hand_example():
    # 4 pixels of 10, 4 of 20, 8 of 30 -> cdf counts 4, 8, 16; cdf_min = 4, N = 16
    img = np.array([10] * 4 + [20] * 4 + [30] * 8, np.uint8).reshape(4, 4)
    lut = equalization_mapping(img, "opencv")
    assert (lut[10], lut[20], lut[30]) == (0, round(255 * 4 / 12), 255)
    tb = equalization_mapping(img, "textbook")
    assert (tb[10], tb[20], tb[30]) == (round(255 * 4 / 16), round(255 * 8 / 16), 255)


def test_histogram_counts_and_type_check():
    img = SPECIAL["odd"]
    h = histogram(img)
    assert h.sum() == img.size and h.shape == (256,)
    with pytest.raises(TypeError):
        histogram(img.astype(np.float32))


# --------------------------------------------------------------------------- convolution / boundaries
@pytest.mark.parametrize("name", ["tiny", "odd", "even", "constant", "single"])
@pytest.mark.parametrize("mode", ["zero", "replicate", "symmetric", "reflect"])
def test_convolution_matches_filter2d(name, mode):
    img = SPECIAL[name]
    if mode == "reflect" and min(img.shape) < 2:
        pytest.skip("OpenCV REFLECT_101 needs >= 2 pixels per axis")
    flags = {"zero": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE,
             "symmetric": cv2.BORDER_REFLECT, "reflect": cv2.BORDER_REFLECT_101}
    k = RNG.normal(size=(3, 5))
    ours = sp.convolve2d(img, k, mode, correlate=True)
    ref = cv2.filter2D(img.astype(np.float64), -1, k, borderType=flags[mode])
    assert np.allclose(ours, ref, atol=1e-9)


def test_kernel_flip():
    """Convolution with an impulse image reproduces the kernel; correlation rotates it."""
    img = np.zeros((7, 7))
    img[3, 3] = 1
    k = np.arange(9, dtype=float).reshape(3, 3)
    assert np.allclose(sp.convolve2d(img, k, "zero")[2:5, 2:5], k)
    assert np.allclose(sp.convolve2d(img, k, "zero", correlate=True)[2:5, 2:5], k[::-1, ::-1])


def test_kernel_normalisation_preserves_constant_images():
    c = SPECIAL["constant"].astype(float)
    for k in (sp.box_kernel(5), sp.gaussian_kernel(1.3)):
        assert abs(k.sum() - 1) < 1e-12
        assert np.allclose(sp.convolve2d(c, k, "reflect"), 117)
    # zero padding darkens the border of a constant image (expected, documented)
    assert sp.convolve2d(c, sp.box_kernel(3), "zero")[0, 0] < 117


def test_padding_modes_by_hand():
    row = np.array([[1, 2, 3, 4]])
    assert sp.pad_image(row, 0, 2, "zero").tolist() == [[0, 0, 1, 2, 3, 4, 0, 0]]
    assert sp.pad_image(row, 0, 2, "replicate").tolist() == [[1, 1, 1, 2, 3, 4, 4, 4]]
    assert sp.pad_image(row, 0, 2, "reflect").tolist() == [[3, 2, 1, 2, 3, 4, 3, 2]]
    assert sp.pad_image(row, 0, 2, "symmetric").tolist() == [[2, 1, 1, 2, 3, 4, 4, 3]]
    assert sp.pad_image(row, 0, 2, "wrap").tolist() == [[3, 4, 1, 2, 3, 4, 1, 2]]


def test_manual_trace_example():
    """The 3x3 example of the report / defence guide."""
    f = np.array([[10, 10, 10, 80], [10, 200, 10, 80], [10, 10, 10, 80], [10, 10, 10, 80]], float)
    out = sp.convolve2d_naive(f, sp.box_kernel(3), "zero")
    assert abs(out[1, 1] - (8 * 10 + 200) / 9) < 1e-9
    assert sp.median_filter(f, 3, "zero")[1, 1] == 10
    assert np.allclose(sp.convolve2d(f, sp.box_kernel(3), "zero"), out)


@pytest.mark.parametrize("bad", [0, 2, 4, -3, 2.5])
def test_invalid_kernel_sizes(bad):
    with pytest.raises(ImageError):
        sp.box_kernel(bad)
    with pytest.raises(ImageError):
        sp.median_filter(SPECIAL["odd"], bad)


def test_invalid_parameters():
    with pytest.raises(ImageError):
        sp.gaussian_kernel(0)
    with pytest.raises(ImageError):
        sp.gaussian_kernel(-1)
    with pytest.raises(ImageError):
        sp.pad_image(SPECIAL["odd"], 1, 1, "mirror")
    with pytest.raises(ImageError):
        sp.convolve2d(SPECIAL["odd"], np.ones((2, 2)))
    with pytest.raises(ImageError):
        fq.freq_lowpass(SPECIAL["odd"], "gaussian", 0)
    with pytest.raises(ImageError):
        fq.freq_lowpass(SPECIAL["odd"], "triangle", 10)
    with pytest.raises(ImageError):
        fq.freq_lowpass(SPECIAL["odd"], "butterworth", 10, order=0)
    with pytest.raises(ImageError):
        as_gray_uint8(np.zeros((4, 4, 3)))
    with pytest.raises(ImageError):
        as_gray_uint8(None)


def test_median_removes_isolated_impulse_and_keeps_edges():
    f = np.zeros((9, 9))
    f[:, 5:] = 200
    g = f.copy()
    g[2, 2] = 255
    out = sp.median_filter(g, 3)
    assert out[2, 2] == 0
    assert np.array_equal(out, f)            # the vertical edge is kept exactly


# --------------------------------------------------------------------------- frequency domain
@pytest.mark.parametrize("shape", [(5, 5), (6, 6), (5, 8), (7, 4)])
def test_distance_grid_centre_matches_fftshift(shape):
    D = fq.distance_grid(*shape)
    imp = np.zeros(shape)
    imp[0, 0] = 1                              # DC only after fft
    F = np.fft.fftshift(np.fft.fft2(np.ones(shape)))
    cy, cx = np.unravel_index(np.argmax(np.abs(F)), shape)
    assert D[cy, cx] == 0


def test_fft_roundtrip_and_real_output():
    img = SPECIAL["odd"].astype(float)
    back = np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(img))))
    assert np.allclose(back.real, img) and np.abs(back.imag).max() < 1e-9
    _, det = fq.apply_transfer(img, lambda s: fq.lowpass_transfer(s, "gaussian", 20), return_details=True)
    g = np.fft.ifft2(np.fft.ifftshift(det["G"]))
    assert np.abs(g.imag).max() < 1e-8         # symmetric real H -> real result


@pytest.mark.parametrize("kind", ["ideal", "butterworth", "gaussian"])
def test_frequency_masks(kind):
    H = fq.lowpass_transfer((64, 64), kind, 10)
    assert H[32, 32] == pytest.approx(1.0)
    assert 0 <= H.min() and H.max() <= 1
    D = fq.distance_grid(64, 64)
    assert np.allclose(H[D == 5], H[D == 5][0])              # radially symmetric
    HP = fq.highpass_transfer((64, 64), kind, 10)
    assert np.allclose(H + HP, 1)
    if kind == "butterworth":
        assert H[D == 10].mean() == pytest.approx(0.5)      # half power at D0
    if kind == "gaussian":
        assert H[D == 10].mean() == pytest.approx(np.exp(-0.5))


def test_lowpass_dc_preserved_and_black_constant_images():
    for name in ("black", "white", "constant"):
        img = SPECIAL[name].astype(float)
        for kind in ("ideal", "butterworth", "gaussian"):
            out = fq.freq_lowpass(img, kind, 15)
            assert np.allclose(out, img, atol=1e-6)
        assert np.all(np.isfinite(fq.log_magnitude_spectrum(img)))
        assert np.all(np.isfinite(fq.homomorphic_filter(img)))


def test_gaussian_lpf_equals_spatial_gaussian():
    img = natural(128, 128).astype(float)
    s = 2.0
    d0 = fq.gaussian_sigma_to_d0(s, 256)
    a = fq.freq_lowpass(img, "gaussian", d0, pad="reflect")
    b = sp.gaussian_filter(img, s, boundary="symmetric")
    assert np.abs(a - b)[10:-10, 10:-10].mean() < 0.5


# --------------------------------------------------------------------------- metrics
def test_metrics_known_values():
    a = SPECIAL["odd"]
    b = np.clip(a.astype(int) + 10, 0, 255).astype(np.uint8)
    assert mse(a, a) == 0 and psnr(a, a) == float("inf") and ssim(a, a) == pytest.approx(1.0)
    m = np.mean((a.astype(float) - b) ** 2)
    assert mse(a, b) == pytest.approx(m)
    assert psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2 / m))
    assert psnr(a, b) == pytest.approx(cv2.PSNR(a, b))
    assert 0 < ssim(a, b) < 1
    with pytest.raises(ImageError):
        mse(a, a[:-1])


# --------------------------------------------------------------------------- noise detection
def test_noise_estimation_and_type():
    f = natural(160, 200)
    rng = np.random.default_rng(1)
    for sigma in (5, 15, 30):
        g = np.clip(np.round(gaussian_noise(f, sigma, rng)), 0, 255).astype(np.uint8)
        assert abs(estimate_noise_sigma_flat(g) - sigma) < 0.25 * sigma + 1
    sp_img = np.clip(salt_pepper(f, 0.1, rng), 0, 255).astype(np.uint8)
    a = analyze(sp_img)
    assert a["impulse_fraction"] > 0.05
    assert analyze(f)["impulse_fraction"] == 0.0


# --------------------------------------------------------------------------- restoration
def test_motion_psf_properties():
    k = rs.motion_psf(9, 0)
    assert k.sum() == pytest.approx(1.0)
    assert np.count_nonzero(k.sum(axis=1) > 1e-9) == 1          # horizontal line
    assert np.allclose(rs.motion_psf(9, 90), rs.motion_psf(9, 0).T)   # 90 deg = transposed line


def test_wiener_restores_known_blur():
    f = natural(128, 160).astype(float)
    psf = rs.gaussian_psf(2.0)
    g = np.clip(rs.blur(f, psf), 0, 255)
    r = rs.wiener_deconvolve(g, psf, 1e-3)
    assert psnr(f.astype(np.uint8), np.clip(np.round(r), 0, 255).astype(np.uint8)) > \
        psnr(f.astype(np.uint8), np.round(g).astype(np.uint8)) + 2


def test_psf2otf_no_shift():
    """Wiener with a delta PSF must return the input unchanged (no translation)."""
    f = natural().astype(float)
    delta = np.zeros((5, 5))
    delta[2, 2] = 1
    assert np.allclose(rs.wiener_deconvolve(f, delta, 0.0), f, atol=1e-6)


def test_motion_estimation():
    f = natural(200, 240)
    g = np.clip(np.round(rs.blur(f, rs.motion_psf(15, 30))), 0, 255)
    ang, length, _, peak = rs.estimate_motion_blur(g)
    assert min(abs(ang - 30), 180 - abs(ang - 30)) < 5
    assert abs(length + 1.1 - 15) < 2.5


def test_gaussian_blur_estimation():
    f = natural(160, 200).astype(float)
    assert rs.estimate_gaussian_blur(np.round(rs.blur(f, rs.gaussian_psf(2.0)))) == pytest.approx(2.0, abs=0.5)


# --------------------------------------------------------------------------- analysis / intensity
def test_adjacency():
    toy = np.array([[1, 0], [0, 1]], bool)
    assert connected_components(toy, 4)[1] == 2
    assert connected_components(toy, 8)[1] == 1
    assert len(neighbours(0, 0, (5, 5), 4)) == 2 and len(neighbours(2, 2, (5, 5), 8)) == 8


def test_intensity_transforms():
    img = SPECIAL["odd"]
    assert np.array_equal(it.gamma_correct(img, 1.0), img)
    assert it.gamma_correct(img, 0.5).mean() > img.mean() > it.gamma_correct(img, 2.0).mean()
    s = it.contrast_stretch(np.array([[70, 110, 150]] * 3, np.uint8), 0, 100)
    assert s.min() == 0 and s.max() == 255
    assert np.array_equal(it.contrast_stretch(SPECIAL["constant"]), SPECIAL["constant"])


def test_degradation_reproducible():
    f = natural()
    assert np.array_equal(degrade(f, "gauss15", 123), degrade(f, "gauss15", 123))
    assert not np.array_equal(degrade(f, "gauss15", 123), degrade(f, "gauss15", 124))
