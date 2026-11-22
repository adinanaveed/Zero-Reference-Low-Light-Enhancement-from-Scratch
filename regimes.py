"""Make images of a KNOWN darkness/noise regime, so the Random Forest has free labels.
Regime label = darkness_level * 3 + noise_level  ->  9 classes (3 darkness x 3 noise)."""
import numpy as np
import cv2
from features import extract_features
from noise import add_gaussian

# (name, gamma, scale): dark = scale * img ** gamma  (bigger gamma / smaller scale = darker)
DARK_LEVELS = [("mild", 1.5, 0.60), ("medium", 2.2, 0.35), ("severe", 3.0, 0.25)]
NOISE_SIGMAS = [0, 10, 25]          # Gaussian sigma on the 0-255 scale
N_REGIMES = len(DARK_LEVELS) * len(NOISE_SIGMAS)


def regime_name(label):
    d, n = divmod(int(label), len(NOISE_SIGMAS))
    return f"{DARK_LEVELS[d][0]}-dark / sigma={NOISE_SIGMAS[n]}"


def darken(img, level):
    _, g, s = DARK_LEVELS[level]
    return (s * np.power(img, g)).astype(np.float32)


def make_regime_image(img, label, rng):
    d, n = divmod(int(label), len(NOISE_SIGMAS))
    return add_gaussian(darken(img, d), NOISE_SIGMAS[n], rng)   # noise is added AFTER darkening


def load_rgb(path, size=256):
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


def build_dataset(paths, size=256, seed=0):
    """For every well-lit image make all 9 regimes. Returns X (features), y (labels)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for p in paths:
        img = load_rgb(p, size)
        if img is None:
            continue
        for label in range(N_REGIMES):
            X.append(extract_features(make_regime_image(img, label, rng)))
            y.append(label)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(0.5, 0.2, (256, 256, 3)), 0, 1).astype(np.float32)
    for label in range(N_REGIMES):
        out = make_regime_image(img, label, rng)
        print(f"{label}  {regime_name(label):28s} mean brightness = {out.mean():.3f}")
