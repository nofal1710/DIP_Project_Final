# Robust Image Enhancement and Restoration System

Digital Image Processing semester project, An-Najah National University, Computer Engineering.

| Student | ID |
|---|---|
| Mohammad Nofal | 12216963 |
| Amal Al-Deek | 12143997 |

**Domain:** outdoor and urban scenes under poor illumination (night, dusk, overcast sky,
strong shadows, through a windshield), plus documents with uneven shading.
**Method:** classical digital image processing only. There are no learned or pre-trained models.

The system has two pipelines:

* **v1** (tag `v1.0`, kept for comparison) always applies auto-gamma, then CLAHE, then automatic denoising.
* **v2 (adaptive)** first **detects** which problems an image has (low light, over-exposure,
  low contrast, uneven illumination, Gaussian noise, salt-and-pepper noise, Gaussian blur,
  motion blur). It then runs **only the stages that are needed**, with parameters derived from
  measured image statistics, and **logs every decision and its reason**. An image with no
  detected problem is returned unchanged.

---

## 1. Installation (Windows)

1. Install Python 3.10–3.13 from python.org and tick **"Add python.exe to PATH"**.
2. Unzip the project, open the `dip_project` folder, type `cmd` in the address bar, and press Enter.
3. Create and activate a virtual environment, then install the dependencies:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, use `python3` and `source .venv/bin/activate`.

## 2. Run the application (GUI)

```bat
streamlit run app/gui.py
```

The app opens in the browser at `http://localhost:8501`. Stop it with Ctrl+C in the terminal.

| Sidebar mode | What it does |
|---|---|
| Automatic (adaptive v2) | frozen v2: detection, then only the needed stages |
| Adaptive v2 - editable | force any problem flag on/off; edit the stage order and the main parameters |
| Manual (fixed stages) | choose every stage and parameter yourself (kernel size, sigma, gamma, D0, CLAHE, boundary) |
| Original v1 | the frozen v1 pipeline |

| Tab | Content |
|---|---|
| Process | original vs processed, histograms and centred spectra before/after, measured properties, detection with rules, decisions with reasons, every stage, runtime, MSE/PSNR/SSIM when a clean reference is given, downloads (image, stages, parameters, metrics) |
| Compare v1 vs v2 | both pipelines on the same image |
| Restoration (Wiener) | Gaussian or motion PSF (sigma, length, angle), Wiener K, "estimate PSF" button; compared with the inverse filter, unsharp masking and high-frequency emphasis; shows the PSF, \|H\| and the Wiener filter |
| Operation lab | one operation with a slider (gamma, stretch, HE scratch vs OpenCV, CLAHE, mean/median/Gaussian/Laplacian, adaptive local filter, ideal/Butterworth/Gaussian LPF/HPF with mask and spectra, homomorphic) |
| Manual trace | padded 3×3 neighbourhood, kernel and products for one pixel; n_k / CDF / s_k table of a 4×4 block |
| Degrade | controlled degradations of any clean image |

## 3. Command-line pipeline

```bat
python scripts\enhance.py data\sources\U04.png
python scripts\enhance.py my_folder --out outputs\cli
python scripts\enhance.py data\degraded\U03__gauss15.png --reference data\clean\U03.png
python scripts\enhance.py photo.jpg --mode v1
python scripts\enhance.py photo.jpg --mode manual --order denoise illumination contrast --contrast he --gamma 0.5
python scripts\enhance.py blurred.png --force motion_blur
python scripts\enhance.py --help
```

Each image gets a folder containing every intermediate stage, `final.png`, `decisions.txt`
(detection and decisions) and `report.json` (metrics, parameters, times).

## 4. Tests

```bat
python -m pytest -q tests
```

The suite has 90 tests: 89 pass and 1 is skipped. The skip is OpenCV's REFLECT_101 mode, which
cannot handle a 1-pixel axis. The tests cover black, white, constant, tiny, odd- and even-sized
images, colour (RGB/RGBA) and grayscale, invalid parameters and kernel sizes, HE and convolution
against OpenCV, boundary modes checked by hand, kernel flipping and normalisation, FFT round-trip
and real output, frequency masks, MSE/PSNR/SSIM, noise estimation and type, motion and Gaussian
PSF estimation, Wiener restoration, clean-image preservation, dataset split integrity, seed
reproducibility, no test-image leakage, and full-pipeline and CLI integration.

## 5. Reproduce every experiment

```bat
python experiments\run_all.py
```

This takes about 25–35 minutes. It rebuilds every table in `results\tables`, every figure in
`results\figures` and the log `results\experiment_log.jsonl`. It also re-fits and re-freezes
`config\pipeline_v2.json` from the code defaults, using development images only, and then runs
the held-out test. All random degradations use fixed seeds, so the numbers are identical on
every run; only the timings vary. To rebuild the dataset itself:
`python scripts\fetch_public_images.py` (internet needed), then `python scripts\make_dataset.py`.

| Script | Question |
|---|---|
| exp0_analysis | histograms, intensity ranges, neighbourhoods, 4-/8-adjacency |
| exp_scratch_vs_opencv | from-scratch HE and convolution vs OpenCV (accuracy, time, boundary modes, small/odd images) |
| exp1_intensity_histogram | gamma / stretch / HE / CLAHE / homomorphic under low contrast and uneven light; when enhancement worsens the image |
| exp2_spatial_filters | mean / median / Gaussian, kernel size, two noise types, noise removal vs edge preservation |
| exp3_frequency | spectra, ideal / Butterworth / Gaussian LPF and HPF, cut-off, Butterworth order, ringing, spatial vs frequency (quality, time) |
| exp4_processing_order | v1: four orders, frozen v1 |
| exp5_final_evaluation | v1 on the held-out images |
| exp6_detection | v2: detector features, thresholds fitted on dev |
| exp7_noise | noise type / level estimation, Gaussian sigma effect, adaptive local filter |
| exp8_restoration | Wiener K, PSF mismatch, PSF estimation, Wiener vs unsharp / Laplacian / HFE |
| exp9_illumination | uneven-illumination methods, low-light / night / over-exposure targets, low-contrast method |
| exp10_adaptive_pipeline | v2: four orders, ablation study, clean preservation, freeze |
| exp11_final_test | held-out test: v1 vs v2, detection accuracy, failure cases, real images, oracle diagnostic |

## 6. Dataset

```
data/raw/user/      11 team photographs (U01-U11), originals
data/raw/public/    19 public test images (scikit-image, OpenCV samples)
data/sources/       30 colour sources, longest side 640 px
data/clean/         20 clean references (grayscale)
data/real/          10 real degraded images (no reference)
data/degraded/      280 clean/degraded pairs = 20 references x 14 degradations
data/manifest.csv   id, file, source, original URL, author, licence, category, observed degradation, split
data/degradations.csv  every pair: degradation, parameters, ground-truth problems, seed, split
data/duplicate_check.csv  closest pairs by 64-bit difference hash (no duplicates found)
```

* The split is fixed: **10 test images** (U04, U09, U11, sk_page real; U07, U10, sk_coffee,
  cv_building, cv_graf1, cv_smarties references) and 20 development images. Test images are
  used only by `exp5` and `exp11`.
* There are 11 original degradations: gauss15, gauss30, sp05, sp15, uneven, lowcontrast,
  lowlight, blur2, and three combinations. Three were added in v2: motion15, overexposure and
  combo_blur_noise. The 220 original pairs are byte-identical to v1.
* **Provenance:** every manifest row has a `provenance_evidence` column that says where its
  information was found. All 8 scikit-image images are documented: 6 with author and licence
  from the scikit-image docstrings, and page and moon under the scikit-image repository licence
  (BSD-3-Clause) with no documented author. Three OpenCV samples were traced to their original
  datasets: graf1 (Oxford VGG Graffiti), rubberwhale1 (Middlebury optical flow) and baboon
  (USC-SIPI Mandrill 4.2.03). For the other 8 OpenCV samples only the repository licence
  (Apache-2.0) is known, and the manifest says `NOT DOCUMENTED`. All 11 team photos were taken by
  Mohammad Nofal.

## 7. Project structure

| Path | Content |
|---|---|
| `dip/spatial.py` | **from scratch**: padding (zero, replicate, reflect, symmetric, wrap), 2-D convolution, naive loop version, mean / Gaussian / median / Laplacian / unsharp / Sobel, adaptive local noise filter |
| `dip/histogram.py` | **from scratch**: histogram, CDF, equalisation mapping (textbook and OpenCV variants) |
| `dip/intensity.py` | negative, log, gamma, auto-gamma, contrast stretching, piecewise linear, CLAHE (OpenCV) |
| `dip/frequency.py` | FFT filtering (numpy.fft): ideal / Butterworth / Gaussian LPF and HPF, high-frequency emphasis, homomorphic filter, spectrum display |
| `dip/restoration.py` | Gaussian and motion PSFs, PSF→OTF, Wiener deconvolution, inverse filter, re-blur sigma estimation, cepstral motion estimation |
| `dip/detect.py` | degradation detector: features and threshold rules with written reasons |
| `dip/adaptive.py` | adaptive pipeline v2 (conditional stages, adaptive parameters, decision log) |
| `dip/pipeline.py` | original pipeline v1 |
| `dip/metrics.py` | MSE, PSNR (from scratch), SSIM (scikit-image), no-reference descriptors, edge-preservation index |
| `dip/analysis.py` | neighbourhoods, N4/N8, connected components (BFS) |
| `dip/degrade.py` | degradation models, parameters and ground-truth labels |
| `dip/validation.py` | input validation and clear error messages |
| `config/` | `frozen_pipeline.json` (v1), `pipeline_v1.json` (copy), `pipeline_v2.json` (frozen v2) |
| `app/gui.py` | Streamlit application |
| `scripts/` | dataset scripts, CLI |
| `experiments/` | E0–E11 and `run_all.py` |
| `tests/` | unit and integration tests |
| `results/` | tables, figures, intermediate outputs, log; `results/v1_original/` = the v1 results |
| `report/` | technical report (Word and PDF) |
| `defense/` | Arabic study guide for the oral defence (not part of the submission) |

## 8. Algorithms in v2 (short)

| Problem | Detected by (dev-fitted threshold) | Processing |
|---|---|---|
| salt & pepper | share of 0/255 pixels that differ from their 3×3 median by more than 60 | 3×3 median, repeated while impulses remain (max 2) |
| Gaussian noise | Immerkaer σ estimate on the flattest half (clipped pixels excluded) | adaptive local noise filter (Gonzalez §5.3), 5×5, σ_η = 1.2 σ̂ |
| Gaussian blur | re-blur gradient ratio σ = σ0/√(R²−1) | Wiener deconvolution, Gaussian PSF(σ̂), K from noise/signal |
| motion blur | depth of the cepstrum minimum | Wiener, motion PSF from the cepstrum minimum (angle, length) |
| uneven illumination | spread of the smoothed background | CLAHE, clip 1.0 |
| low light / over-exposure | mean intensity | gamma chosen so that the mean reaches a target (night scenes use a lower target) |
| low contrast | p1–p99 range | percentile stretch 0.5–99.5 % |

## 9. Main results (held-out test, from `results/tables/exp11_*`)

* **Synthetic test cases** (84 = 6 references × 14 degradations), mean SSIM:
  input 0.550, v1 0.744, v2 0.766. Mean PSNR: 16.8, 18.0 and 19.5 dB.
* **Cases where the output is worse than the input** (SSIM lower, or PSNR more than 0.5 dB lower):
  25 for v2, 38 for v1.
* **Clean test images:** SSIM after v1 0.859, after v2 0.944.
* **Detection on test:** reliable for salt & pepper, motion blur, Gaussian noise and Gaussian blur
  (F1 0.91–1.00). Weak for uneven illumination (F1 0.40), low contrast (0.29) and over-exposure
  (0.52), which make many false alarms on scenes unlike the development set.
* **Diagnostic:** with the true problem labels instead of the detector, the same stages reach
  SSIM 0.832 and PSNR 24.0 dB. Detection, not processing, is the main remaining weakness.

## 10. Known limitations

* The detector thresholds were fitted on a small, mostly synthetic development set. They transfer
  poorly to bright product photos and documents (over-exposure false alarms) and to real photos.
  Uneven illumination cannot be reliably separated from naturally dark regions in a single image.
* The low-light rule did not fire on the real night and dusk test photos (their mean is above
  the threshold), so v2 leaves them almost unchanged; v1 brightens them more.
* Wiener deblurring needs an accurate PSF. On real, mildly soft photos it can amplify noise (U09).
  Motion estimation was validated only on synthetic linear motion.
* Information lost to clipping (over-exposure) or to zeros of the blur transfer function
  cannot be recovered.
* SSIM is insensitive to smooth illumination changes; PSNR penalises any global tone change.

See `AI_DISCLOSURE.md`, `CONTRIBUTIONS.md`, `CHANGELOG.md`, `COMPLIANCE_CHECKLIST.md` and
`EXPERIMENT_LOG.md`.
