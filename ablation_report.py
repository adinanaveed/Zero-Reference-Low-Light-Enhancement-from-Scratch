"""Loss ablation report: full model vs. four models trained with one loss turned off.
Prints a table (PSNR, SSIM, brightness, colour imbalance, high-frequency energy) and saves a comparison figure."""
import csv, os
import numpy as np, cv2, torch
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from data import LOLDataset
from model import DCENet

OUT = "/content/drive/MyDrive/lowlight_project/outputs"
MODELS = {                                   # name -> checkpoint
    "full (E04_col20)": f"{OUT}/E04_col20/dce_ep50.pth",
    "no spatial":       f"{OUT}/abl_no_spa/dce_ep50.pth",
    "no exposure":      f"{OUT}/abl_no_exp/dce_ep50.pth",
    "no colour":        f"{OUT}/abl_no_col/dce_ep50.pth",
    "no smoothness":    f"{OUT}/abl_no_tv/dce_ep50.pth",
}
FIG_IDX = [0, 4, 8]                          # LOL test photos shown in the figure


def to_np(t):
    return t.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def extra_stats(out):
    """brightness: mean pixel value | colour: spread of the R,G,B channel means (0 = balanced)
    | hf: mean absolute Laplacian of the grey image (higher = more fine texture or noise)"""
    gray = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_RGB2GRAY)
    hf = float(np.abs(cv2.Laplacian(gray, cv2.CV_32F)).mean())
    return float(out.mean()), float(out.reshape(-1, 3).mean(0).std()), hf


def tag(arr, text):
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    out = Image.new("RGB", (im.width, im.height + 18))
    ImageDraw.Draw(out).text((4, 3), text, fill=(255, 255, 255))
    out.paste(im, (0, 18))
    return out


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = LOLDataset(split="test", with_gt=True)
    nets = {}
    for name, ck in MODELS.items():
        if not os.path.exists(ck):
            print(f"missing checkpoint, skipping: {name} ({ck})")
            continue
        m = DCENet().to(dev)
        m.load_state_dict(torch.load(ck, map_location=dev)); m.eval()
        nets[name] = m

    rows, fig_rows = [], {i: [] for i in FIG_IDX}
    for name, net in nets.items():
        vals = []
        for i in range(len(ds)):
            low, high = ds[i]
            with torch.no_grad():
                out = to_np(net(low.unsqueeze(0).to(dev))[0][0])
            gt = to_np(high)
            vals.append((psnr(gt, out, data_range=1.0), ssim(gt, out, channel_axis=2, data_range=1.0),
                         *extra_stats(out)))
            if i in fig_rows:
                fig_rows[i].append(tag(out, name))
        rows.append((name, *np.mean(vals, axis=0)))

    gt_stats = np.mean([extra_stats(to_np(ds[i][1])) for i in range(len(ds))], axis=0)
    print(f"{'model':20s} PSNR   SSIM   bright  colour  hf")
    for r in rows:
        print(f"{r[0]:20s} {r[1]:.2f}  {r[2]:.3f}  {r[3]:.3f}   {r[4]:.3f}   {r[5]:.4f}")
    print(f"{'ground truth':20s}  -      -     {gt_stats[0]:.3f}   {gt_stats[1]:.3f}   {gt_stats[2]:.4f}")

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/ablation_results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "psnr", "ssim", "brightness", "colour_imbalance", "hf_energy"])
        w.writerows(rows)

    if nets:
        lines = []
        for i in FIG_IDX:
            low, high = ds[i]
            panels = [tag(to_np(low), "input")] + fig_rows[i] + [tag(to_np(high), "ground truth")]
            line = Image.new("RGB", (sum(p.width for p in panels), panels[0].height))
            x = 0
            for p in panels:
                line.paste(p, (x, 0)); x += p.width
            lines.append(line)
        sheet = Image.new("RGB", (lines[0].width, sum(l.height for l in lines)))
        y = 0
        for l in lines:
            sheet.paste(l, (0, y)); y += l.height
        sheet.save(f"{OUT}/ablation_figure.png")
        print(f"Saved {OUT}/ablation_results.csv and {OUT}/ablation_figure.png")
