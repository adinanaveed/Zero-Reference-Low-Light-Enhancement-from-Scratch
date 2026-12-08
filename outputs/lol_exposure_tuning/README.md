# LOL Exposure & Color-Weight Tuning Previews

Epoch-by-epoch visual progression grids showing how we tuned Zero-DCE on the LOL dataset:

| Folder | Original Run Name | Settings | LOL PSNR / SSIM |
| :--- | :--- | :--- | :---: |
| **`01_sanity_test/`** | `test` | 2-epoch pipeline verification run | — |
| **`02_base_E06/`** | `base` | Exposure $E = 0.6$, $w_{\\text{col}} = 5$, 100 epochs | 13.01 dB / 0.588 |
| **`03_E05/`** | `E05` | Exposure $E = 0.5$, $w_{\\text{col}} = 5$, 50 epochs | 13.85 dB / 0.606 |
| **`04_E04/`** | `E04` | Exposure $E = 0.4$, $w_{\\text{col}} = 5$, 50 epochs | 14.06 dB / 0.623 |
| **`05_E05_col20/`** | `E05_col20` | Exposure $E = 0.5$, $w_{\\text{col}} = 20$, 50 epochs | 14.46 dB / 0.615 |
| **`06_E04_col20/`** | `E04_col20` | Exposure $E = 0.4$, $w_{\\text{col}} = 20$, 50 epochs | 14.38 dB / 0.631 |
