# Adaptive Low-Light Image Enhancement for Nighttime Object Detection

An end-to-end evaluation and adaptive routing framework built on **Zero-DCE** (implemented from scratch in PyTorch without high-level training wrappers) paired with a frozen **YOLOv8n** object detector. We investigate whether low-light enhancement improves downstream object detection across Gaussian noise levels ($\sigma \in \{0, 10, 25\}$), perform a single-loss-removed ablation study, and build an adaptive router (comparing a **200-tree Random Forest** and a **Neural MLP**) that selectively assigns no, weak, or strong enhancement per image.

---

## 👥 Group Members
- **Adina Naveed**
- **Ayesha Imran**

---

## 📌 Architectural Overview & Key Findings

1. **Zero-DCE Backbone (`model.py`, `losses.py`, `train.py`, `enhance.py`):**
   A 7-layer symmetric CNN (`79,416` parameters) that estimates 24 pixel-wise curve parameter maps across 8 iterative quadratic enhancement steps:
   $$LE_n(x) = LE_{n-1}(x) + \alpha_n(x) LE_{n-1}(x)(1 - LE_{n-1}(x))$$
   Trained end-to-end using four custom zero-reference losses with starting weights $W = (1, 10, 5, 200)$:
   - **Spatial Consistency Loss ($\mathcal{L}_{spa}$):** Preserves adjacent $4 \times 4$ regional contrast differences.
   - **Exposure Control Loss ($\mathcal{L}_{exp}$):** Aligns $16 \times 16$ patch intensities toward target exposure $E \in \{0.6, 0.5, 0.4\}$.
   - **Color Constancy Loss ($\mathcal{L}_{col}$):** Enforces Gray-World RGB channel balance (tested at $w_{\text{col}} = 5$ and $w_{\text{col}} = 20$).
   - **Illumination Smoothness Loss ($\mathcal{L}_{tv}$):** Regularizes spatial gradients of the learned curve maps.

   ```math
\mathcal{L}_{\text{total}} = W_{\text{spa}}\mathcal{L}_{\text{spa}} + W_{\text{exp}}\mathcal{L}_{\text{exp}} + W_{\text{col}}\mathcal{L}_{\text{col}} + W_{\text{tv}}\mathcal{L}_{\text{tv}}

3. **Loss Ablation Study (`ablation_report.py`):**
   Retraining four single-loss-removed variants confirmed that **exposure control ($\mathcal{L}_{exp}$)** and **color constancy ($\mathcal{L}_{col}$)** are the two indispensable terms governing reconstruction quality.

4. **Adaptive Illumination & Noise Router (`features.py`, `regimes.py`, `router.py`, `router_nn.py`, `compare_router.py`, `demo_router.py`):**
   - Extracts **17 global image statistics** from a $256 \times 256$ input copy (mean/std brightness, 7 brightness percentiles, 3 RGB channel means, histogram entropy, gradient energy, robust noise estimate, noise-to-brightness ratio, and dark-pixel fraction).
   - Predicts one of **9 degradation regimes** ($3\text{ darkness levels} \times 3\text{ noise levels }\sigma \in \{0, 10, 25\}$), trained on `7,092` synthetic samples (`1,773` held-out validation samples) generated from 485 LOL and 500 COCO images.
   - Compares a **200-tree Random Forest (`router.py`)** against a **17-64-32-9 Neural MLP (`router_nn.py`)** (ReLU, 0.1 dropout, softmax) to route each image to **no enhancement**, **weak enhancement** (`E04_col20`), or **strong enhancement** (`ex_noise`).

---

## 📊 Summary of Results

### 1. Image Quality on LOL Test Set (15 Pairs)
| Method | PSNR (dB) | SSIM |
| :--- | :---: | :---: |
| No enhancement | 7.82 | 0.189 |
| Gamma 0.4 | 14.91 | 0.727 |
| Hist. equalisation | 14.41 | 0.574 |
| CLAHE | 9.55 | 0.417 |
| Zero-DCE ($E=0.6$, base) | 13.01 | 0.588 |
| Zero-DCE ($E=0.5$) | 13.85 | 0.606 |
| Zero-DCE ($E=0.4$) | 14.06 | 0.623 |
| `E04_col20` ($E=0.4, w_{\text{col}}=20$) | 14.38 | 0.631 |
| `E05_col20` ($E=0.5, w_{\text{col}}=20$) | **14.46** | 0.615 |
| `ex_base` (LOL + 1,500 ExDark) | 12.70 | 0.579 |
| `ex_noise` (LOL + ExDark + noise) | 12.03 | 0.569 |

### 2. Object Detection (`mAP@0.5`) on 300 ExDark Images (YOLOv8n)
| Method | $\sigma = 0$ | $\sigma = 10$ | $\sigma = 25$ |
| :--- | :---: | :---: | :---: |
| Native (no enhancement) | **0.300** | **0.189** | **0.071** |
| Gamma 0.4 | 0.193 | 0.108 | 0.036 |
| Zero-DCE base ($E=0.6$) | 0.113 | 0.045 | 0.012 |
| `E04_col20` | 0.111 | 0.044 | 0.029 |
| `E05_col20` | 0.113 | 0.044 | 0.025 |
| `ex_base` | 0.110 | 0.041 | 0.052 |
| `ex_noise` | 0.104 | 0.034 | 0.052 |
| **Router (Random Forest)** | **0.248** | **0.174** | **0.064** |
| **Router (Neural MLP)** | **0.248** | **0.172** | **0.067** |

---

## 📁 Repository Layout

```text
Zero-Reference-Low-Light-Enhancement-from-Scratch/
├── data.py                  # LOL & ExDark dataset loaders and preprocessing
├── model.py                 # 7-layer DCE-Net architecture (79,416 params)
├── losses.py                # Zero-reference losses (spatial, exposure, color, TV)
├── train.py                 # Training loop with gradient clipping and preview grids
├── enhance.py               # Single-image and batch enhancement inference
├── ablation_report.py       # Single-loss-removed ablation evaluation & plotting
├── features.py              # 17-feature global illumination & noise extractor
├── regimes.py               # 9-regime degradation generator (LOL + COCO)
├── router.py                # 200-tree Random Forest regime router training/inference
├── router_nn.py             # 17-64-32-9 Neural MLP regime router training/inference
├── compare_router.py        # Benchmark comparing RF router, MLP router & fixed baselines
├── demo_router.py           # Generates side-by-side per-image router decision visuals
├── evaluate.py              # PSNR and SSIM evaluation on LOL test pairs
├── noise.py                 # Deterministic Gaussian noise injection (sigma = 0, 10, 25)
├── detect.py                # Frozen YOLOv8n mAP@0.5 evaluation across 12 ExDark classes
├── docs/                    # Final IEEE-style report PDF, presentation slides, pipeline figure
└── outputs/                 # Evaluation CSVs, console logs, demo grids, and tuning previews
    ├── lol_exposure_tuning/ # Epoch-by-epoch visual grids for E=0.6, 0.5, 0.4 & col20 runs
    ├── ablation_results.csv # Loss ablation metrics
    ├── ablation_figure.png  # Visual comparison of single-loss-removed variants
    ├── compare_router.csv   # Router vs. fixed enhancement detection comparison
    ├── detect_results.csv   # ExDark detection benchmark table
    ├── eval_*.txt           # Saved LOL PSNR/SSIM evaluation logs
    └── demo_*.png           # Per-image router decision visualizations
