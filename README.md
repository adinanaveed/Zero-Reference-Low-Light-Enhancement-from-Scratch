# Self-Supervised Zero-Reference Low-Light Image Enhancement

An end-to-end implementation of **Zero-DCE (Deep Curve Estimation)** built completely from scratch in PyTorch without high-level framework dependencies. This project evaluates self-supervised light restoration and its direct impact on downstream object detection performance under extreme low-light and noisy environmental conditions.

---

## 👥 Group Members
* **Adina Naveed**
* **Ayesha Imran**

---

## 📌 Project Overview
Standard computer vision architectures suffer severe performance degradation in underexposed and low-contrast environments. This repository implements **DCE-Net**, a lightweight 7-layer convolutional neural network ($\sim 79\text{K}$ parameters) that dynamically estimates 24 pixel-wise curve parameter maps across 8 iterative quadratic transformations:

$$LE_n(x) = LE_{n-1}(x) + \alpha_n(x) LE_{n-1}(x)(1 - LE_{n-1}(x))$$

The model requires no paired high-exposure ground truth images and is trained end-to-end using four non-reference loss functions implemented from scratch using native PyTorch tensors:
1. **Spatial Consistency Loss ($\mathcal{L}_{spa}$):** Preserves adjacent pixel contrast and boundary relationships.
2. **Exposure Control Loss ($\mathcal{L}_{exp}$):** Measures regional patch intensity ($16 \times 16$) deviation from target exposure ($E = 0.6$).
3. **Color Constancy Loss ($\mathcal{L}_{col}$):** Enforces Gray-World color balance across RGB channels.
4. **Illumination Smoothness Loss ($\mathcal{L}_{tv}$):** Restricts spatial variability in curve parameter maps.

$$\mathcal{L}_{total} = W_{spa}\mathcal{L}_{spa} + W_{exp}\mathcal{L}_{exp} + W_{col}\mathcal{L}_{col} + W_{tv}\mathcal{L}_{tv}$$

---

## 📁 Repository Layout

```text
LowLight-Vision-AI/
├── data.py        # Dataset loaders for LOL, ExDark, and SICE benchmarks
├── model.py       # From-scratch PyTorch implementation of the 7-layer DCE-Net
├── losses.py      # Custom tensor implementations of L_spa, L_exp, L_col, and L_tv
├── train.py       # Training loop, optimization, and checkpoint management
├── evaluate.py    # Metric calculation pipeline (PSNR, SSIM, NIQE, LOE)
├── noise.py       # Synthetic Gaussian & Poisson-Gaussian noise degradation generator
└── detect.py     # Downstream object detection evaluation harness (YOLOv8 mAP@0.5)
