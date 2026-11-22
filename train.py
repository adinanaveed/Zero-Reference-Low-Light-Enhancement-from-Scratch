import os, argparse, torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from data import LOLDataset
from model import DCENet
from losses import total_loss, DEFAULT_W

OUT = "/content/drive/MyDrive/lowlight_project/outputs"   # checkpoints and previews are saved in Drive

def init_weights(m):
    if isinstance(m, torch.nn.Conv2d):
        torch.nn.init.normal_(m.weight, 0.0, 0.02)

def train(epochs=100, bs=8, lr=1e-4, w=DEFAULT_W, E=0.6, name="base"):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    loader = DataLoader(LOLDataset(split="train"), batch_size=bs, shuffle=True, drop_last=True)
    model = DCENet().to(dev); model.apply(init_weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    fixed = next(iter(DataLoader(LOLDataset(split="train"), batch_size=4))).to(dev)

    for ep in range(1, epochs + 1):
        run = {"total": 0, "spa": 0, "exp": 0, "col": 0, "tv": 0}
        for x in loader:
            x = x.to(dev)
            enh, A = model(x)
            loss, parts = total_loss(enh, x, A, w, E)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            run["total"] += loss.item()
            for k, v in parts.items(): run[k] += v.item()
        n = len(loader)
        print(f"ep {ep:3d} | " + " ".join(f"{k} {v/n:.4f}" for k, v in run.items()))
        if ep % 10 == 0 or ep == epochs:
            torch.save(model.state_dict(), f"{OUT}/{name}/dce_ep{ep}.pth")
            with torch.no_grad():
                out, _ = model(fixed)
            save_image(torch.cat([fixed, out]), f"{OUT}/{name}/preview_ep{ep}.png", nrow=4)
    return model

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--name", default="base")
    p.add_argument("--E", type=float, default=0.6)
    for k in DEFAULT_W: p.add_argument(f"--w_{k}", type=float, default=DEFAULT_W[k])
    a = p.parse_args()
    train(a.epochs, E=a.E, name=a.name, w={k: getattr(a, f"w_{k}") for k in DEFAULT_W})
