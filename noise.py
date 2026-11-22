"""Synthetic sensor noise. Images are float arrays in [0, 1], shape (H, W, 3)."""
import numpy as np


def add_gaussian(img, sigma, rng=None):
    """Gaussian noise. sigma is on the 0-255 scale (e.g. 5, 10, 25)."""
    if sigma <= 0:
        return img.astype(np.float32).copy()
    rng = rng or np.random.default_rng()
    noisy = img + rng.normal(0.0, sigma / 255.0, img.shape)
    return np.clip(noisy, 0, 1).astype(np.float32)


def add_poisson_gaussian(img, peak=30.0, sigma=3.0, rng=None):
    """More realistic sensor noise: shot noise (Poisson) plus read noise (Gaussian).
    Lower 'peak' = fewer photons = noisier image."""
    rng = rng or np.random.default_rng()
    shot = rng.poisson(np.clip(img, 0, 1) * peak) / peak
    read = rng.normal(0.0, sigma / 255.0, img.shape)
    return np.clip(shot + read, 0, 1).astype(np.float32)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    img = np.full((64, 64, 3), 0.2, dtype=np.float32)
    for s in [0, 5, 10, 25]:
        out = add_gaussian(img, s, rng)
        print(f"gaussian sigma={s:2d}  measured std = {(out - img).std() * 255:.1f}")
    out = add_poisson_gaussian(img, rng=rng)
    print("poisson-gaussian  measured std =", round(float((out - img).std() * 255), 1))
