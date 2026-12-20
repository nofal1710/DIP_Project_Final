| image | degradation | SSIM_in | SSIM_v1 | SSIM_v2 | PSNR_in | PSNR_v2 | missed | false | v2_stages |
|---|---|---|---|---|---|---|---|---|---|
| cv_smarties | uneven | 0.901 | 0.810 | 0.601 | 10.168 | 5.447 | uneven_illumination | overexposure | illumination: gamma 2.50 (darken) |
| cv_smarties | combo_blur_noise | 0.816 | 0.725 | 0.527 | 27.428 | 16.342 |  | overexposure | deblur: Wiener deconvolution, Gaussian PSF sigma 1.82, K=0.0217 | illumination: gamma 2.50 (darken) |
| cv_smarties | motion15 | 0.897 | 0.769 | 0.639 | 24.690 | 16.788 |  | overexposure | deblur: Wiener deconvolution, motion PSF length 15.0px angle 30 deg, K=0.0030 | illumination: gamma 2.50 (darken) |
| cv_building | uneven | 0.880 | 0.933 | 0.703 | 13.577 | 15.326 |  | gaussian_blur | deblur: Wiener deconvolution, Gaussian PSF sigma 0.97, K=0.0030 | illumination: CLAHE clip 1.0 |
| cv_smarties | blur2 | 0.946 | 0.789 | 0.815 | 28.082 | 17.705 |  | overexposure | deblur: Wiener deconvolution, Gaussian PSF sigma 2.25, K=0.0030 | illumination: gamma 2.50 (darken) |
| sk_coffee | combo_blur_noise | 0.600 | 0.640 | 0.505 | 25.193 | 21.613 |  | uneven_illumination | deblur: Wiener deconvolution, Gaussian PSF sigma 1.51, K=0.0244 | illumination: CLAHE clip 1.0 |
| cv_building | combo_blur_noise | 0.673 | 0.718 | 0.579 | 23.639 | 21.295 |  | uneven_illumination | deblur: Wiener deconvolution, Gaussian PSF sigma 1.55, K=0.0126 | illumination: CLAHE clip 1.0 |
| sk_coffee | motion15 | 0.756 | 0.711 | 0.720 | 24.987 | 20.995 |  | uneven_illumination | deblur: Wiener deconvolution, motion PSF length 15.0px angle 30 deg, K=0.0030 | illumination: CLAHE clip 1.0 |
| U07 | combo_blur_noise | 0.582 | 0.648 | 0.552 | 24.296 | 20.615 |  | uneven_illumination | deblur: Wiener deconvolution, Gaussian PSF sigma 1.60, K=0.0237 | illumination: CLAHE clip 1.0 |
| sk_coffee | blur2 | 0.738 | 0.707 | 0.737 | 25.783 | 22.097 |  | uneven_illumination | deblur: Wiener deconvolution, Gaussian PSF sigma 2.37, K=0.0030 | illumination: CLAHE clip 1.0 |
| U10 | combo_blur_noise | 0.456 | 0.510 | 0.479 | 22.379 | 21.010 |  | uneven_illumination | deblur: Wiener deconvolution, Gaussian PSF sigma 1.56, K=0.0212 | illumination: CLAHE clip 1.0 |
| cv_building | motion15 | 0.706 | 0.683 | 0.750 | 22.174 | 20.991 |  | uneven_illumination | deblur: Wiener deconvolution, motion PSF length 15.0px angle 30 deg, K=0.0030 | illumination: CLAHE clip 1.0 |
| U10 | gauss15 | 0.674 | 0.522 | 0.720 | 24.761 | 23.881 |  | uneven_illumination | denoise: adaptive local noise filter, window 5x5, sigma_eta=19.6 | illumination: CLAHE clip 1.0 |
| U07 | blur2 | 0.699 | 0.702 | 0.756 | 24.765 | 20.686 |  | uneven_illumination | deblur: Wiener deconvolution, Gaussian PSF sigma 2.26, K=0.0030 | illumination: CLAHE clip 1.0 |
| cv_building | blur2 | 0.784 | 0.777 | 0.857 | 24.042 | 23.382 |  | uneven_illumination | deblur: Wiener deconvolution, Gaussian PSF sigma 2.19, K=0.0030 | illumination: CLAHE clip 1.0 |
| cv_smarties | combo_uneven_noise_blur | 0.437 | 0.749 | 0.544 | 10.409 | 5.395 | uneven_illumination | overexposure | denoise: adaptive local noise filter, window 5x5, sigma_eta=11.8 | illumination: gamma 2.50 (darken) |
| U10 | blur2 | 0.510 | 0.547 | 0.632 | 22.681 | 21.368 |  | uneven_illumination | deblur: Wiener deconvolution, Gaussian PSF sigma 2.29, K=0.0030 | illumination: CLAHE clip 1.0 |
| U07 | motion15 | 0.623 | 0.604 | 0.751 | 22.903 | 20.868 |  | uneven_illumination | deblur: Wiener deconvolution, motion PSF length 15.0px angle 30 deg, K=0.0030 | illumination: CLAHE clip 1.0 |
| U10 | motion15 | 0.491 | 0.513 | 0.717 | 21.786 | 19.749 |  | uneven_illumination | deblur: Wiener deconvolution, motion PSF length 15.0px angle 30 deg, K=0.0030 | illumination: CLAHE clip 1.0 |
| U07 | gauss15 | 0.533 | 0.673 | 0.777 | 24.738 | 21.891 |  | uneven_illumination | denoise: adaptive local noise filter, window 5x5, sigma_eta=18.1 | illumination: CLAHE clip 1.0 |
| cv_building | gauss15 | 0.581 | 0.756 | 0.829 | 25.000 | 23.974 |  | uneven_illumination | denoise: adaptive local noise filter, window 5x5, sigma_eta=17.0 | illumination: CLAHE clip 1.0 |
| cv_smarties | gauss15 | 0.488 | 0.751 | 0.759 | 26.748 | 17.243 |  | overexposure | denoise: adaptive local noise filter, window 5x5, sigma_eta=14.4 | illumination: gamma 2.50 (darken) |
| sk_coffee | gauss15 | 0.487 | 0.658 | 0.782 | 24.796 | 23.727 |  | uneven_illumination | denoise: adaptive local noise filter, window 5x5, sigma_eta=18.5 | illumination: CLAHE clip 1.0 |
| cv_smarties | gauss30 | 0.241 | 0.204 | 0.589 | 20.825 | 15.616 |  | overexposure | denoise: adaptive local noise filter, window 5x5, sigma_eta=27.0 | illumination: gamma 2.50 (darken) |
| cv_smarties | combo_uneven_sp | 0.254 | 0.815 | 0.696 | 11.256 | 7.240 | uneven_illumination | overexposure | impulse: median 3x3 x1 | illumination: gamma 2.50 (darken) |
