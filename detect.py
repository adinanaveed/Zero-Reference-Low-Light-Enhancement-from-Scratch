"""Detection mAP@0.5 on ExDark with a FROZEN pretrained YOLOv8:
native vs. enhanced images, at several synthetic noise levels."""
import os, argparse, random, csv
import numpy as np
import torch
from PIL import Image

ROOT = "/content/drive/MyDrive/lowlight_project/data/ExDark"
OUT = "/content/drive/MyDrive/lowlight_project/outputs"
CKPT = f"{OUT}/base/dce_ep100.pth"
CLASSES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
           "Chair", "Cup", "Dog", "Motorbike", "People", "Table"]
CLS_IDX = {c.lower(): i for i, c in enumerate(CLASSES)}
# COCO class id (what YOLOv8 predicts) -> ExDark class index
COCO2EX = {1: 0, 8: 1, 39: 2, 5: 3, 2: 4, 15: 5, 56: 6, 41: 7, 16: 8, 3: 9, 0: 10, 60: 11}
MAX_SIDE = 640


def parse_annotation(path):
    """ExDark line format: 'Class l t w h ...' (lines starting with % are comments).
    Returns boxes as [x1, y1, x2, y2] and class indices."""
    boxes, labels = [], []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            p = line.split()
            if p[0].lower() not in CLS_IDX or len(p) < 5:
                continue
            l, t, w, h = map(float, p[1:5])
            boxes.append([l, t, l + w, t + h])
            labels.append(CLS_IDX[p[0].lower()])
    return boxes, labels


def load_samples(n, seed=0):
    images, anns = {}, {}
    for dp, _, fn in os.walk(f"{ROOT}/images"):
        if "__MACOSX" in dp:
            continue
        for f in fn:
            if not f.startswith("._"):
                images[f] = os.path.join(dp, f)
    for dp, _, fn in os.walk(f"{ROOT}/annotations"):
        if "__MACOSX" in dp:
            continue
        for f in fn:
            if f.endswith(".txt") and not f.startswith("._"):
                anns[f[:-4]] = os.path.join(dp, f)       # '2015_03280.jpg.txt' -> '2015_03280.jpg'
    keys = sorted(k for k in anns if k in images)
    random.Random(seed).shuffle(keys)
    return [(images[k], anns[k]) for k in keys[:n]]


def load_image(path):
    img = Image.open(path).convert("RGB")
    scale = min(1.0, MAX_SIDE / max(img.size))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0, scale


def make_enhancers(ckpt, dev):
    from model import DCENet
    model = DCENet().to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()

    def zero_dce(img):
        t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(dev)
        with torch.no_grad():
            out = model(t)[0]
        return out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

    return {"native": lambda x: x,
            "gamma0.4": lambda x: np.power(x, 0.4),
            "zero_dce": zero_dce}


def evaluate(samples, enhancers, sigmas, yolo, dev):
    from torchmetrics.detection import MeanAveragePrecision
    from noise import add_gaussian
    rows = []
    for sigma in sigmas:
        for name, enhance in enhancers.items():
            metric = MeanAveragePrecision(iou_thresholds=[0.5])
            for i, (ip, ap) in enumerate(samples):
                img, scale = load_image(ip)
                gt_boxes, gt_labels = parse_annotation(ap)
                # same noise for every method (seeded by image index) -> fair comparison
                noisy = add_gaussian(img, sigma, np.random.default_rng(i))
                out = np.clip(enhance(noisy), 0, 1)
                pil = Image.fromarray((out * 255).astype(np.uint8))
                r = yolo.predict(pil, conf=0.001, verbose=False, device=dev)[0]
                b = r.boxes.xyxy.cpu().numpy()
                s = r.boxes.conf.cpu().numpy()
                c = r.boxes.cls.cpu().numpy().astype(int)
                keep = [j for j, k in enumerate(c) if k in COCO2EX]
                preds = dict(
                    boxes=torch.tensor(b[keep], dtype=torch.float32).reshape(-1, 4),
                    scores=torch.tensor(s[keep], dtype=torch.float32),
                    labels=torch.tensor([COCO2EX[c[j]] for j in keep], dtype=torch.int64))
                target = dict(
                    boxes=(torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4) * scale),
                    labels=torch.tensor(gt_labels, dtype=torch.int64))
                metric.update([preds], [target])
            m = float(metric.compute()["map_50"])
            print(f"noise sigma={sigma:2d} | {name:9s} | mAP@0.5 = {m:.4f}", flush=True)
            rows.append((sigma, name, m))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="number of ExDark images to use")
    ap.add_argument("--sigmas", type=int, nargs="+", default=[0, 10, 25])
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--weights", default="yolov8n.pt")
    a = ap.parse_args()

    from ultralytics import YOLO
    dev = 0 if torch.cuda.is_available() else "cpu"
    samples = load_samples(a.n)
    assert samples, "No matching image/annotation pairs found. Check the ExDark paths."
    print(f"{len(samples)} ExDark images")
    rows = evaluate(samples, make_enhancers(a.ckpt, "cuda" if torch.cuda.is_available() else "cpu"),
                    a.sigmas, YOLO(a.weights), dev)

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/detect_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["noise_sigma", "method", "mAP50"])
        w.writerows(rows)
    print(f"Saved {OUT}/detect_results.csv")
