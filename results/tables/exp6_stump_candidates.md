| flag | feature | op | threshold_F0.5 | dev_F0.5 | threshold_balanced_acc | dev_balanced_acc |
|---|---|---|---|---|---|---|
| low_light | mean | < | 60.941 | 0.949 | 60.941 | 0.992 |
| low_light | p50 | < | 54.000 | 0.881 | 57.500 | 0.967 |
| low_light | p95 | < | 121.500 | 0.754 | 149.000 | 0.918 |
| overexposure | mean | > | 160.870 | 0.963 | 139.284 | 0.980 |
| overexposure | p50 | > | 165.000 | 0.963 | 165.000 | 0.964 |
| overexposure | p5 | > | 102.000 | 0.783 | 53.500 | 0.888 |
| overexposure | clipped_bright | > | 0.111 | 0.783 | 0.045 | 0.890 |
| low_contrast | dynamic_range | < | 71.500 | 0.929 | 79.500 | 0.990 |
| low_contrast | std | < | 18.030 | 0.828 | 23.182 | 0.969 |
| uneven_illumination | illum_trend | > | 0.721 | 0.511 | 0.721 | 0.741 |
| uneven_illumination | illum_unevenness | > | 0.419 | 0.541 | 0.419 | 0.753 |
| gaussian_noise | noise_sigma | > | 4.886 | 0.940 | 4.886 | 0.968 |
| salt_pepper | impulse_fraction | > | 0.023 | 1.000 | 0.023 | 1.000 |
| gaussian_blur | blur_sigma | > | 0.949 | 0.699 | 0.949 | 0.810 |
| motion_blur | motion_anisotropy | < | 0.407 | 0.686 | 0.518 | 0.918 |
| motion_blur | motion_cepstrum_peak | > | 11.039 | 1.000 | 11.039 | 1.000 |
