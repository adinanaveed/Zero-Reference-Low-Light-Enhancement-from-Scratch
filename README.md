# Self-Supervised RF-Conditioned Low-Light Image Enhancement

An end-to-end implementation of an **Adaptive Random Forest-Conditioned Zero-DCE Framework** built from scratch in PyTorch without high-level framework dependencies. This project combines classical machine learning (a Random Forest parameter router) with deep learning (Conditioned DCE-Net CNN) to adaptively enhance low-light images based on extractable illumination and noise statistics.

---

## 👥 Group Members
* **Adina Naveed (Member A):** 
* **Ayesha Imran (Member B):** 

---

## 📌 Architectural Overview & Technical Novelty

Standard Zero-DCE applies identical curve estimation parameters across all underexposure levels. To solve cold-start and over-exposure failure modes, this repository implements an **Adaptive RF-Conditioned DCE-Net**:

1. **Feature Extraction:** Computes global spatial features (Mean Luminance, Contrast Variance, Spatial Entropy, Laplacian Noise Estimate) from input RGB images using OpenCV.
2. **Random Forest Parameter Router:** Classifies the underexposure/noise regime and outputs dynamic loss weight vectors $(W_{spa}, W_{exp}, W_{col}, W_{tv})$.
3. **Conditioned DCE-Net:** A 7-layer CNN ($\sim 79\text{K}$ parameters) conditioned by the Random Forest embedding to estimate 24 pixel-wise curve parameter maps across 8 iterative quadratic transformations:

$$LE_n(x) = LE_{n-1}(x) + \alpha_n(x) LE_{n-1}(x)(1 - LE_{n-1}(x))$$

### Non-Reference Loss Functions (`losses.py`)
Trained end-to-end using four custom PyTorch tensor loss functions:
1. **Spatial Consistency Loss ($\mathcal{L}_{spa}$):** Preserves adjacent pixel contrast relationships across $4 \times 4$ local regions.
2. **Exposure Control Loss ($\mathcal{L}_{exp}$):** Measures regional patch intensity ($16 \times 16$) deviation from target exposure ($E = 0.6$).
3. **Color Constancy Loss ($\mathcal{L}_{col}$):** Enforces Gray-World color balance across RGB channels.
4. **Illumination Smoothness Loss ($\mathcal{L}_{tv}$):** Restricts spatial variability in curve parameter maps.

$$\mathcal{L}_{total} = W_{spa}\mathcal{L}_{spa} + W_{exp}\mathcal{L}_{exp} + W_{col}\mathcal{L}_{col} + W_{tv}\mathcal{L}_{tv}$$

---

## 📁 Repository Layout

```text
Zero-Reference-Low-Light-Enhancement-from-Scratch/
├── data.py        
├── model.py      
├── losses.py      
├── train.py      
├── enhance.py   
├── features.py    
├── regimes.py    
├── router.py      
├── evaluate.py    
├── noise.py       
└── detect.py     
