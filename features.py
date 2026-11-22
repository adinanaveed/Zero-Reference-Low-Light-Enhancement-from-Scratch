"""Global features of one image, used as the Random Forest input.
Always pass an RGB float32 image in [0, 1] resized to 256x256 (see regimes.load_rgb),
so synthetic and real images are measured the same way."""
import numpy as np
import cv2

PCTS = [1, 5, 25, 50, 75, 95, 99]
FEATURE_NAMES = (["mean", "std"] + [f"p{p}" for p in PCTS] +
                 ["mean_R", "mean_G", "mean_B", "entropy", "grad_energy",
                  "noise_est", "noise_rel", "dark_frac"])


def extract_features(img):
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    f = [gray.mean(), gray.std()]
    f += list(np.percentile(gray, PCTS))
    f += [img[..., 0].mean(), img[..., 1].mean(), img[..., 2].mean()]

    hist, _ = np.histogram(gray, bins=32, range=(0, 1))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    f.append(float(-(p * np.log2(p)).sum()))                       # brightness entropy

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    f.append(float(np.sqrt(gx ** 2 + gy ** 2).mean()))             # edge / texture energy

    lap = cv2.Laplacian(gray * 255.0, cv2.CV_32F)
    noise = float(np.median(np.abs(lap)) / 0.6745 / np.sqrt(20))   # robust noise estimate
    f.append(noise)
    f.append(noise / (gray.mean() * 255.0 + 1.0))                  # noise relative to brightness
    f.append(float((gray < 0.1).mean()))                           # fraction of very dark pixels
    return np.array(f, dtype=np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    img = rng.random((256, 256, 3)).astype(np.float32)
    v = extract_features(img)
    print(len(FEATURE_NAMES), "names,", v.shape[0], "features")
    for n, x in zip(FEATURE_NAMES, v):
        print(f"{n:12s} {x:.4f}")
