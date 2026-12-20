| order | illumination | contrast | degradation | PSNR | SSIM | s | n |
|---|---|---|---|---|---|---|---|
| input (no processing) | - | - | combo_lowlight_noise | 10.419 | 0.362 | 0.000 | 14 |
| O1 denoise>illum>contrast | auto_gamma | clahe1.5 | combo_lowlight_noise | 21.416 | 0.674 | 0.062 | 14 |
| O1 denoise>illum>contrast | auto_gamma | stretch | combo_lowlight_noise | 18.490 | 0.621 | 0.064 | 14 |
| O1 denoise>illum>contrast | homomorphic | clahe1.5 | combo_lowlight_noise | 16.426 | 0.526 | 0.140 | 14 |
| O1 denoise>illum>contrast | homomorphic | stretch | combo_lowlight_noise | 15.406 | 0.560 | 0.143 | 14 |
| O2 illum>contrast>denoise | auto_gamma | clahe1.5 | combo_lowlight_noise | 21.664 | 0.684 | 0.105 | 14 |
| O2 illum>contrast>denoise | auto_gamma | stretch | combo_lowlight_noise | 16.126 | 0.591 | 0.086 | 14 |
| O2 illum>contrast>denoise | homomorphic | clahe1.5 | combo_lowlight_noise | 17.975 | 0.648 | 0.189 | 14 |
| O2 illum>contrast>denoise | homomorphic | stretch | combo_lowlight_noise | 15.792 | 0.634 | 0.180 | 14 |
| O3 illum>denoise>contrast | auto_gamma | clahe1.5 | combo_lowlight_noise | 21.150 | 0.625 | 0.080 | 14 |
| O3 illum>denoise>contrast | auto_gamma | stretch | combo_lowlight_noise | 15.597 | 0.583 | 0.081 | 14 |
| O3 illum>denoise>contrast | homomorphic | clahe1.5 | combo_lowlight_noise | 16.406 | 0.614 | 0.174 | 14 |
| O3 illum>denoise>contrast | homomorphic | stretch | combo_lowlight_noise | 15.096 | 0.556 | 0.173 | 14 |
| O4 denoise>illum>contrast>sharpen | auto_gamma | clahe1.5 | combo_lowlight_noise | 21.233 | 0.639 | 0.083 | 14 |
| O4 denoise>illum>contrast>sharpen | auto_gamma | stretch | combo_lowlight_noise | 18.290 | 0.588 | 0.082 | 14 |
| O4 denoise>illum>contrast>sharpen | homomorphic | clahe1.5 | combo_lowlight_noise | 16.106 | 0.481 | 0.156 | 14 |
| O4 denoise>illum>contrast>sharpen | homomorphic | stretch | combo_lowlight_noise | 15.294 | 0.528 | 0.153 | 14 |
| input (no processing) | - | - | combo_uneven_sp | 14.818 | 0.349 | 0.000 | 14 |
| O1 denoise>illum>contrast | auto_gamma | clahe1.5 | combo_uneven_sp | 18.577 | 0.817 | 0.062 | 14 |
| O1 denoise>illum>contrast | auto_gamma | stretch | combo_uneven_sp | 15.836 | 0.795 | 0.063 | 14 |
| O1 denoise>illum>contrast | homomorphic | clahe1.5 | combo_uneven_sp | 17.365 | 0.776 | 0.133 | 14 |
| O1 denoise>illum>contrast | homomorphic | stretch | combo_uneven_sp | 17.374 | 0.806 | 0.137 | 14 |
| O2 illum>contrast>denoise | auto_gamma | clahe1.5 | combo_uneven_sp | 18.815 | 0.819 | 0.066 | 14 |
| O2 illum>contrast>denoise | auto_gamma | stretch | combo_uneven_sp | 18.169 | 0.783 | 0.065 | 14 |
| O2 illum>contrast>denoise | homomorphic | clahe1.5 | combo_uneven_sp | 17.929 | 0.801 | 0.144 | 14 |
| O2 illum>contrast>denoise | homomorphic | stretch | combo_uneven_sp | 16.550 | 0.783 | 0.143 | 14 |
| O3 illum>denoise>contrast | auto_gamma | clahe1.5 | combo_uneven_sp | 18.741 | 0.820 | 0.062 | 14 |
| O3 illum>denoise>contrast | auto_gamma | stretch | combo_uneven_sp | 15.868 | 0.795 | 0.063 | 14 |
| O3 illum>denoise>contrast | homomorphic | clahe1.5 | combo_uneven_sp | 18.019 | 0.825 | 0.137 | 14 |
| O3 illum>denoise>contrast | homomorphic | stretch | combo_uneven_sp | 17.308 | 0.805 | 0.142 | 14 |
| O4 denoise>illum>contrast>sharpen | auto_gamma | clahe1.5 | combo_uneven_sp | 18.435 | 0.807 | 0.083 | 14 |
| O4 denoise>illum>contrast>sharpen | auto_gamma | stretch | combo_uneven_sp | 15.785 | 0.791 | 0.082 | 14 |
| O4 denoise>illum>contrast>sharpen | homomorphic | clahe1.5 | combo_uneven_sp | 17.047 | 0.741 | 0.156 | 14 |
| O4 denoise>illum>contrast>sharpen | homomorphic | stretch | combo_uneven_sp | 17.236 | 0.795 | 0.155 | 14 |
| input (no processing) | - | - | combo_uneven_noise_blur | 17.086 | 0.448 | 0.000 | 14 |
| O1 denoise>illum>contrast | auto_gamma | clahe1.5 | combo_uneven_noise_blur | 18.267 | 0.631 | 0.062 | 14 |
| O1 denoise>illum>contrast | auto_gamma | stretch | combo_uneven_noise_blur | 15.534 | 0.628 | 0.065 | 14 |
| O1 denoise>illum>contrast | homomorphic | clahe1.5 | combo_uneven_noise_blur | 17.157 | 0.552 | 0.145 | 14 |
| O1 denoise>illum>contrast | homomorphic | stretch | combo_uneven_noise_blur | 17.242 | 0.636 | 0.140 | 14 |
| O2 illum>contrast>denoise | auto_gamma | clahe1.5 | combo_uneven_noise_blur | 18.176 | 0.647 | 0.099 | 14 |
| O2 illum>contrast>denoise | auto_gamma | stretch | combo_uneven_noise_blur | 15.384 | 0.620 | 0.083 | 14 |
| O2 illum>contrast>denoise | homomorphic | clahe1.5 | combo_uneven_noise_blur | 17.578 | 0.633 | 0.177 | 14 |
| O2 illum>contrast>denoise | homomorphic | stretch | combo_uneven_noise_blur | 17.638 | 0.663 | 0.172 | 14 |
| O3 illum>denoise>contrast | auto_gamma | clahe1.5 | combo_uneven_noise_blur | 18.017 | 0.618 | 0.067 | 14 |
| O3 illum>denoise>contrast | auto_gamma | stretch | combo_uneven_noise_blur | 15.459 | 0.622 | 0.069 | 14 |
| O3 illum>denoise>contrast | homomorphic | clahe1.5 | combo_uneven_noise_blur | 17.356 | 0.628 | 0.170 | 14 |
| O3 illum>denoise>contrast | homomorphic | stretch | combo_uneven_noise_blur | 16.914 | 0.649 | 0.171 | 14 |
| O4 denoise>illum>contrast>sharpen | auto_gamma | clahe1.5 | combo_uneven_noise_blur | 18.244 | 0.608 | 0.084 | 14 |
| O4 denoise>illum>contrast>sharpen | auto_gamma | stretch | combo_uneven_noise_blur | 15.545 | 0.612 | 0.084 | 14 |
| O4 denoise>illum>contrast>sharpen | homomorphic | clahe1.5 | combo_uneven_noise_blur | 17.011 | 0.518 | 0.160 | 14 |
| O4 denoise>illum>contrast>sharpen | homomorphic | stretch | combo_uneven_noise_blur | 17.223 | 0.615 | 0.165 | 14 |
