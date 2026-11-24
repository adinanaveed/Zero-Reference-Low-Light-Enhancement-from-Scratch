import sys
import numpy as np, cv2, torch
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from data import LOLDataset
from model import DCENet

CKPT = "/content/drive/MyDrive/lowlight_project/outputs/base/dce_ep100.pth"

def to_np(t):
    return t.clamp(0, 1).permute(1, 2, 0).cpu().numpy()

def gamma(img, g=0.4):
    return np.power(img, g)

def _ycc_apply(img, fn):
    ycc = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = fn(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB) / 255.0

def hist_eq(img):
    return _ycc_apply(img, cv2.equalizeHist)

def clahe(img):
    c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return _ycc_apply(img, c.apply)

def score(pred, gt):
    return (psnr(gt, pred, data_range=1.0),
            ssim(gt, pred, channel_axis=2, data_range=1.0))

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DCENet().to(dev)
    model.load_state_dict(torch.load(sys.argv[1] if len(sys.argv) > 1 else CKPT, map_location=dev)); model.eval()

    ds = LOLDataset(split="test", with_gt=True)
    res = {k: [] for k in ["no enhancement", "gamma 0.4", "hist eq", "CLAHE", "Zero-DCE (ours)"]}
    for low, high in ds:
        gt, lo = to_np(high), to_np(low)
        with torch.no_grad():
            ours = to_np(model(low.unsqueeze(0).to(dev))[0][0])
        for k, p in [("no enhancement", lo), ("gamma 0.4", gamma(lo)), ("hist eq", hist_eq(lo)),
                     ("CLAHE", clahe(lo)), ("Zero-DCE (ours)", ours)]:
            res[k].append(score(p, gt))

    print(f"{'method':18s} PSNR    SSIM")
    for k, v in res.items():
        a = np.array(v).mean(0)
        print(f"{k:18s} {a[0]:.2f}   {a[1]:.3f}")
