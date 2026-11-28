"""Demo: give any photo -> the router decides how much help it needs -> enhanced result.
Usage:  python demo_router.py path/to/photo.jpg [--noise 10] [--router nn|rf]"""
import argparse, os
import numpy as np
from PIL import Image, ImageDraw
import torch
from enhance import Enhancer, OPTIONS, OUT

MAX_SIDE = 640


def label(img_arr, text):
    im = Image.fromarray((np.clip(img_arr, 0, 1) * 255).astype(np.uint8))
    bar = Image.new("RGB", (im.width, 22), (20, 20, 20))
    ImageDraw.Draw(bar).text((6, 5), text, fill=(255, 255, 255))
    out = Image.new("RGB", (im.width, im.height + 22))
    out.paste(bar, (0, 0)); out.paste(im, (0, 22))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--noise", type=float, default=0.0, help="optional extra Gaussian noise (sigma, 0-255 scale)")
    ap.add_argument("--router", default="nn", choices=["nn", "rf"])
    a = ap.parse_args()

    img = Image.open(a.image).convert("RGB")
    if max(img.size) > MAX_SIDE:
        s = MAX_SIDE / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)))
    x = np.asarray(img, dtype=np.float32) / 255.0
    if a.noise > 0:
        from noise import add_gaussian
        x = add_gaussian(x, a.noise, np.random.default_rng(0))

    enh = Enhancer(router=a.router)
    p = enh.option_probs(x)
    print("Router probabilities:  " + "   ".join(f"{o}: {v:.0%}" for o, v in zip(OPTIONS, p)))
    print("Hard decision:", OPTIONS[int(p.argmax())])

    hard = enh(x, "hard")
    soft = enh(x, "soft")
    gamma = np.power(x, 0.4)                       # fixed-curve baseline, for comparison only
    panels = [label(x, "input"), label(hard, f"router hard: {OPTIONS[int(p.argmax())]}"),
              label(soft, "router soft (blend)"), label(gamma, "gamma 0.4 (baseline)")]
    sheet = Image.new("RGB", (sum(i.width for i in panels), max(i.height for i in panels)))
    xo = 0
    for i in panels:
        sheet.paste(i, (xo, 0)); xo += i.width
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/demo_{os.path.splitext(os.path.basename(a.image))[0]}.png"
    sheet.save(path)
    print("Saved", path)
