# Experiment log

Machine-readable log (every run, timestamped): `results/experiment_log.jsonl`.
All numbers below come from `python experiments/run_all.py` (fixed seeds, ~5 min).
Dev = 14 clean references + 6 real images used for design decisions.
Test = 6 clean references + 4 real images, untouched until the pipeline was frozen.

---

### E0 - Image analysis (`exp0_analysis.py`)
* **Goal:** characterise the degradations before choosing methods.
* **Result:** U04 (dusk) mean 65, 99th percentile only 115 -> histogram compressed in the dark
  half. U06 (overcast) p1-p99 = 14-192, std 44 -> low contrast. U08 has 20% of pixels below 30
  and 2.4% above 225 -> strong light/shadow split. Well-exposed U07: mean 123, std 60, entropy 7.75.
* **Adjacency:** text mask of `sk_page`: 267 components with 4-adjacency, 245 with 8-adjacency
  (our BFS = OpenCV). Diagonal strokes of characters are joined only by 8-adjacency.
* **Decision:** dark images need a brightening point transform; overcast/uneven images need
  contrast that adapts locally.

### E-S - From-scratch vs OpenCV (`exp_scratch_vs_opencv.py`)
* Histogram equalisation: identical to `cv2.equalizeHist` on all 30 images (max difference 0).
* Convolution: max |ours - cv2.filter2D| = 8e-13 (floating-point rounding) for mean 3-15, Gaussian
  and all four shared boundary modes; median identical to `cv2.medianBlur` (replicate border).
* Speed: ours is ~10x (mean 3x3) to ~30x (15x15) slower than OpenCV (C++ / SIMD) -> acceptable.
* Boundary: 31x31 mean at the corner, true mean 93.9: zero padding 51.6 (dark frame),
  replicate 93.7, reflect 94.1, wrap 117.3 (pulls in the opposite edge). **Decision: reflect.**

### E1 - Intensity transforms vs histogram equalisation (`exp1_intensity_histogram.py`)
* Sweeps: gamma 0.4 is best for `lowlight` (SSIM 0.973) - matches theory: the degradation used
  gamma 2.2, inverse = 1/2.2 = 0.45. CLAHE clip 1.0-1.5 best for `uneven`; clip 8 drops SSIM to 0.68.
  Homomorphic best at D0 = 3, gL = 0.6 (illumination is very smooth); larger D0 removes scene
  content too.
* Best per degradation (mean SSIM, 14 dev refs): lowcontrast -> CLAHE and homomorphic tie at 0.919
  (stretch 0.911, best PSNR 22.9); lowlight -> auto-gamma 0.947; uneven -> homomorphic 0.923 (none 0.912).
* **When enhancement worsens:** on already-good images every method lowers SSIM (HE 0.79,
  homomorphic+CLAHE 0.78). On a dark noisy image the noise sigma goes 7.9 -> 20.2 (auto-gamma)
  -> 37.8 (HE). HE posterises the smooth sky of U04. A global gamma cannot fix uneven light:
  it brightens the dark side but washes out the bright side.
* **Decision:** auto-gamma for the global level + CLAHE (low clip) for local contrast.

### E2 - Mean / median / Gaussian (`exp2_spatial_filters.py`)
* Gaussian noise: Gaussian filter best (sigma=15: 5x5, SSIM 0.780; sigma=30: 7x7, SSIM 0.677).
* Salt & pepper: median 3x3 best by far (5%: SSIM 0.874 vs 0.616 for the best mean filter; 15%: 0.849).
* Larger kernels always reduce edge preservation (EPI); for the median, 3x3 > 5x5 even at 15%.
* **Decision:** median for impulses, Gaussian for Gaussian-like noise, small kernels.

### E3 - Frequency domain (`exp3_frequency.py`)
* Ringing at D0=30 on a step: ideal 13.4 grey levels overshoot, Butterworth(n=2) 5.0, Gaussian 0.
* gauss30 noise, best D0: ideal 120 (SSIM 0.597), Butterworth 120 (0.668), Gaussian 80 (0.662);
  spatial Gaussian sigma 1.5 (0.680). Gaussian LPF and spatial Gaussian are the same operator
  (D0 = P / (2 pi sigma)); differences come from the coarse D0 grid and boundary treatment.
* Time (640x427): spatial convolution 3 ms (3x3) -> 660 ms (41x41); FFT ~75 ms regardless of
  size. Crossover at about 15x15.
* **Decision:** spatial filters for small kernels in the pipeline; FFT for large/structured
  filters (homomorphic). Ideal LPF rejected (ringing).

### E4 - Processing order (`exp4_processing_order.py`)
* 4 orders x 2 illumination x 2 contrast methods, 14 dev refs x 3 combined degradations.
* Best: **O2 illumination > contrast > denoise**, auto-gamma, CLAHE 1.5: SSIM 0.717, PSNR 19.55
  (input 0.386 / 14.11). Runner-up O1 (denoise first): 0.708 / 19.42. Paired: O2 wins 29 of 42
  cases, mean difference +0.009 (std 0.091) -> small but consistent.
* Why: the automatic denoiser measures noise AFTER the gain, so it uses a stronger filter that
  matches the amplified noise; with impulse noise both orders work because gamma/CLAHE keep the
  extreme values detectable. Adding unsharp masking (O4) lowered SSIM (noise sharpened).
* **Frozen:** `config/frozen_pipeline.json` (commit "Freeze pipeline from Exp 4").

### E5 - Held-out test (`exp5_final_evaluation.py`)
* Synthetic (6 refs x 11 degradations = 66 cases): combined degradations SSIM 0.414 -> 0.729,
  PSNR 12.8 -> 17.2 dB. Worse than input in 12 of 66 cases (uneven-only, blur-only, gauss15 PSNR).
* Real (4 images): mean 33 ms per image. C1 shadows lifted: 3/4 (sk_page darkened by gamma 1.75);
  C3 noise ratio failed on U04/U09 (absolute noise still small: 1.9 and 1.6).
* Failure cases: tone shift on well-exposed images (PSNR drop for gauss15), no deblurring,
  shading on the document is reduced only partly, dark dashboard in U09 not recovered.

---
---

# v2: adaptive pipeline (December 2026)

The v1 entries above are unchanged; v1's tables are also kept in `results/v1_original/`.
Re-running `experiments/run_all.py` reproduces E0–E5 with the same numbers, because the code
changes there are only input validation.

### E-S (additions) - boundary accuracy and small images
* 7×7 mean filter on gauss15 dev images, PSNR of the 10-px border band: zero 20.4 dB,
  wrap 23.6, reflect 26.5, symmetric 26.6, replicate 26.7. Zero and wrap are clearly worse;
  the other three are within 0.25 dB of each other, so keeping *reflect* is justified.
* Images of 1×1 … 7×5 pixels: convolution and HE identical to OpenCV.

### E3 (addition) - Butterworth order (D0 = 30 step / D0 = 60 on gauss30)
* Order n = 1, 2, 4, 8, 16 gives an overshoot of 0, 5.0, 10.3, 12.6 and 13.3 grey levels,
  and SSIM 0.650, 0.613, 0.587, 0.574 and 0.566. A higher order approaches the ideal filter:
  more ringing, lower quality.

### E6 - degradation detection (dev only)
* Features: mean/percentiles, dynamic range, clipped fraction, impulse fraction, flat-region
  noise σ, re-blur σ, cepstrum peak, background unevenness.
* Problems found and fixed on the dev data: (1) the noise estimate was too low on saturated
  regions → clipped pixels excluded; (2) clipped Gaussian noise produces up to 1.5 % 0/255
  pixels → noise measured without impulse pixels, and median pre-filtering only above 2 %.
* Fitting criterion: balanced accuracy → 6/14 clean dev images untouched; F0.5 → motion recall
  0.36; **F1 chosen** (8/14 untouched, mean F1 0.85). Rules: see config/pipeline_v2.json.
* Motion detection with the cepstrum peak: F1 1.00 on dev (anisotropy feature: 0.69).
* Uneven illumination remains ambiguous (F1 0.54): natural dark regions look like shading.

### E7 - noise
* Noise type on dev: Gaussian → 42/42 flagged Gaussian, 0 flagged s&p; s&p → 42/42 flagged
  s&p, 5 also flagged Gaussian (textured images).
* σ estimate: 5.01 / 15.47 / 29.38 for true 5 / 15 / 30.
* Gaussian sigma effect: best σ 1.0 (noise 5 and 15) and 1.5 (noise 30).
* Adaptive local filter (window 5, σ_η = 1.2 σ̂): mean SSIM 0.732 vs 0.706 for the Gaussian
  rule. On clean textured false alarms: SSIM 0.953 vs 0.694. **Chosen.**

### E8 - restoration
* Wiener with the true PSF, best K: blur2 K ≈ 0.001 (SSIM 0.837); motion15 K = 0.01 (0.823);
  blur + noise K = 0.03–0.1. The inverse filter is worse than Wiener in every case.
* PSF mismatch (K = 0.003): σ 2.0 → 0.828, σ 3.0 → 0.683; angle 30° → 0.812, 15° → 0.454,
  90° → 0.234; length 15 → 0.812, 12 → 0.538, 21 → 0.326.
* Motion estimation along the gradient-energy angle: angle error 6.4° ± 6.7, which made
  restoration worse than the input. **Replaced** by the 2-D cepstrum minimum: angle error 0.3°,
  length bias +1.1 px; four further PSFs (L 7–25, 0–150°) within 1° and 0.5 px, detected 54/56.
* K_scale: no value avoids a PSNR drop on blur + noise; rule "best SSIM with at most −1 dB
  PSNR" → K_scale 3.
* Wiener vs sharpening (dev, motion15): input 0.636, unsharp 0.633, HFE 0.630, Laplacian 0.544,
  Wiener with estimated PSF 0.812.

### E9 - illumination and contrast
* Uneven: scored on the 14 uneven images plus the 3 clean false alarms. CLAHE clip 1.0 0.938
  (best), background division with strength 0.5 0.938, homomorphic 0.925; background division
  with strength 1.0 damages the false alarms (0.865).
* Low-light target 0.50 (SSIM 0.964); over-exposure target 0.25 (mildest within 0.002 of the
  best); night target 0.35 = the smallest target that meets C1–C3 on the dev night photo U01.
* Low contrast: stretch 0.5–99.5 % SSIM 0.932, PSNR 25.6 (best); CLAHE 2.0 0.919; HE 0.781.

### E10 - order, ablation, freeze (dev, 14 refs × (clean + 14 degradations))
* Mean SSIM / PSNR: input 0.558 / 20.4; v1 0.743 / 19.1; A 0.811 / 24.9; B 0.806 / 24.9;
  **C (deblur → denoise) 0.815 / 24.9**; D 0.806 / 24.9.
* Ablation, ΔSSIM when a stage is removed: impulse −0.112, denoise −0.090, illumination −0.062,
  deblur −0.011, contrast −0.011.
* Clean dev images: v2 0.979, v1 0.830. **v2 frozen** (config/pipeline_v2.json, "frozen": true).

### E11 - final held-out test (run once after freezing)
* 84 synthetic test cases, mean SSIM / PSNR: input 0.550 / 16.8; v1 0.744 / 18.0;
  **v2 0.766 / 19.5**. Worse than the input: v2 25, v1 38. Clean test images: v2 0.944, v1 0.859.
* Detection F1 on test: s&p 1.00, motion 1.00, Gaussian noise 0.94, Gaussian blur 0.91,
  low light 0.67, over-exposure 0.52, uneven 0.40, low contrast 0.29. Exact match 27/90.
* Diagnostic (no tuning): with the true labels instead of the detector, v2 reaches 0.832 / 24.0.
  **Detection is the bottleneck.**
* Real test images: v2 leaves U04 and U11 almost unchanged (low light not detected); U09
  speckle from Wiener (noise 6.3×); sk_page darkened (false over-exposure). v1 brightens
  U04 and U11.
* Not retuned after this test (no leakage); reported as failures and future work.
