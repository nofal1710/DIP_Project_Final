| image | degradation | SSIM_in | SSIM_v1 | SSIM_v2 | PSNR_in | PSNR_v2 | missed | false | v2_stages |
|---|---|---|---|---|---|---|---|---|---|
| cv_smarties | uneven | 0.901 | 0.810 | 0.601 | 10.168 | 5.447 | uneven_illumination | overexposure | illumination: gamma 2.50 (darken) |
| cv_smarties | combo_blur_noise | 0.816 | 0.725 | 0.527 | 27.428 | 16.342 |  | overexposure | deblur: Wiener deconvolution, Gaussian PSF sigma 1.82, K=0.0217 | illumination: gamma 2.50 (darken) |
| cv_smarties | motion15 | 0.897 | 0.769 | 0.639 | 24.690 | 16.788 |  | overexposure | deblur: Wiener deconvolution, motion PSF length 15.0px angle 30 deg, K=0.0030 | illumination: gamma 2.50 (darken) |
| cv_building | uneven | 0.880 | 0.933 | 0.703 | 13.577 | 15.326 |  | gaussian_blur | deblur: Wiener deconvolution, Gaussian PSF sigma 0.97, K=0.0030 | illumination: CLAHE clip 1.0 |
| cv_smarties | blur2 | 0.946 | 0.789 | 0.815 | 28.082 | 17.705 |  | overexposure | deblur: Wiener deconvolution, Gaussian PSF sigma 2.25, K=0.0030 | illumination: gamma 2.50 (darken) |
