| flag | rule | TP | FP | FN | TN | recall | precision | F1 | balanced_acc |
|---|---|---|---|---|---|---|---|---|---|
| low_light | mean < 60.941 | 28 | 3 | 0 | 179 | 1.000 | 0.903 | 0.949 | 0.992 |
| overexposure | mean > 160.870 | 13 | 0 | 1 | 196 | 0.929 | 1.000 | 0.963 | 0.964 |
| low_contrast | dynamic_range < 71.500 | 13 | 1 | 1 | 195 | 0.929 | 0.929 | 0.929 | 0.962 |
| uneven_illumination | illum_unevenness > 0.419 | 33 | 47 | 9 | 121 | 0.786 | 0.412 | 0.541 | 0.753 |
| gaussian_noise | noise_sigma > 4.886 | 70 | 9 | 0 | 131 | 1.000 | 0.886 | 0.940 | 0.968 |
| salt_pepper | impulse_fraction > 0.023 | 42 | 0 | 0 | 168 | 1.000 | 1.000 | 1.000 | 1.000 |
| gaussian_blur | blur_sigma > 0.949 | 29 | 2 | 13 | 166 | 0.690 | 0.935 | 0.795 | 0.839 |
| motion_blur | motion_cepstrum_peak > 11.039 | 14 | 0 | 0 | 196 | 1.000 | 1.000 | 1.000 | 1.000 |
