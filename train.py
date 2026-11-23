# import os, argparse, torch
# from torch.utils.data import DataLoader
# from torchvision.utils import save_image
# from data import LOLDataset
# from model import DCENet
# from losses import total_loss, DEFAULT_W

# OUT = "/content/drive/MyDrive/lowlight_project/outputs"   # checkpoints and previews are saved in Drive

# def init_weights(m):
#     if isinstance(m, torch.nn.Conv2d):
#         torch.nn.init.normal_(m.weight, 0.0, 0.02)

# def train(epochs=100, bs=8, lr=1e-4, w=DEFAULT_W, E=0.6, name="base"):
#     dev = "cuda" if torch.cuda.is_available() else "cpu"
#     os.makedirs(f"{OUT}/{name}", exist_ok=True)
#     loader = DataLoader(LOLDataset(split="train"), batch_size=bs, shuffle=True, drop_last=True)
#     model = DCENet().to(dev); model.apply(init_weights)
#     opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
#     fixed = next(iter(DataLoader(LOLDataset(split="train"), batch_size=4))).to(dev)

#     for ep in range(1, epochs + 1):
#         run = {"total": 0, "spa": 0, "exp": 0, "col": 0, "tv": 0}
#         for x in loader:
#             x = x.to(dev)
#             enh, A = model(x)
#             loss, parts = total_loss(enh, x, A, w, E)
#             opt.zero_grad(); loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
#             opt.step()
#             run["total"] += loss.item()
#             for k, v in parts.items(): run[k] += v.item()
#         n = len(loader)
#         print(f"ep {ep:3d} | " + " ".join(f"{k} {v/n:.4f}" for k, v in run.items()))
#         if ep % 10 == 0 or ep == epochs:
#             torch.save(model.state_dict(), f"{OUT}/{name}/dce_ep{ep}.pth")
#             with torch.no_grad():
#                 out, _ = model(fixed)
#             save_image(torch.cat([fixed, out]), f"{OUT}/{name}/preview_ep{ep}.png", nrow=4)
#     return model

# if __name__ == "__main__":
#     p = argparse.ArgumentParser()
#     p.add_argument("--epochs", type=int, default=100)
#     p.add_argument("--name", default="base")
#     p.add_argument("--E", type=float, default=0.6)
#     for k in DEFAULT_W: p.add_argument(f"--w_{k}", type=float, default=DEFAULT_W[k])
#     a = p.parse_args()
#     train(a.epochs, E=a.E, name=a.name, w={k: getattr(a, f"w_{k}") for k in DEFAULT_W})
import os, argparse, random, torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, ConcatDataset
import torchvision.transforms as T
from torchvision.utils import save_image
from data import LOLDataset
from model import DCENet
from losses import total_loss, DEFAULT_W

OUT = "/content/drive/MyDrive/lowlight_project/outputs"   # checkpoints and previews are saved in Drive
EXDARK_IMAGES = "/content/drive/MyDrive/lowlight_project/data/ExDark/images"


class ImageFolderFlat(Dataset):
    """Plain list of image files -> 256x256 tensors in [0,1] (no labels needed: Zero-DCE is zero-reference)."""
    def __init__(self, paths, size=256):
        self.paths = paths
        self.tf = T.Compose([T.Resize((size, size)), T.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def exdark_train_paths(n, reserve=1000):
    """n ExDark training images, EXCLUDING the first `reserve` images that detect.py can test on,
    so the detection test set never leaks into training."""
    from detect import load_samples                      # same shuffle/seed as the evaluation
    reserved = {ip for ip, _ in load_samples(reserve)}
    paths = []
    for dp, _, fn in os.walk(EXDARK_IMAGES):
        if "__MACOSX" in dp:
            continue
        for f in fn:
            p = os.path.join(dp, f)
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._") and p not in reserved:
                paths.append(p)
    paths.sort()
    random.Random(0).shuffle(paths)
    return paths[:n]


def init_weights(m):
    if isinstance(m, torch.nn.Conv2d):
        torch.nn.init.normal_(m.weight, 0.0, 0.02)


def train(epochs=100, bs=8, lr=1e-4, w=DEFAULT_W, E=0.6, name="base", exdark_n=0, train_noise=0.0):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(f"{OUT}/{name}", exist_ok=True)

    lol = LOLDataset(split="train")
    if exdark_n > 0:
        ex = ImageFolderFlat(exdark_train_paths(exdark_n))
        dataset = ConcatDataset([lol, ex])
        print(f"training on {len(lol)} LOL + {len(ex)} ExDark images")
    else:
        dataset = lol
        print(f"training on {len(lol)} LOL images")
    loader = DataLoader(dataset, batch_size=bs, shuffle=True, drop_last=True, num_workers=2)

    model = DCENet().to(dev); model.apply(init_weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    fixed = next(iter(DataLoader(lol, batch_size=4))).to(dev)

    for ep in range(1, epochs + 1):
        run = {"total": 0, "spa": 0, "exp": 0, "col": 0, "tv": 0}
        for x in loader:
            x = x.to(dev)
            x_in = x
            if train_noise > 0:
                # noise-aware training: the model sees a noisy input (random sigma in [0, train_noise], 0-255 scale),
                # but the spatial-consistency loss compares against the CLEAN input, so amplified noise is penalised
                sigma = torch.rand(x.size(0), 1, 1, 1, device=dev) * train_noise / 255.0
                x_in = (x + torch.randn_like(x) * sigma).clamp(0, 1)
            enh, A = model(x_in)
            loss, parts = total_loss(enh, x, A, w, E)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            run["total"] += loss.item()
            for k, v in parts.items(): run[k] += v.item()
        n = len(loader)
        print(f"ep {ep:3d} | " + " ".join(f"{k} {v/n:.4f}" for k, v in run.items()), flush=True)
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
    p.add_argument("--exdark_n", type=int, default=0, help="add this many ExDark images to training (0 = LOL only)")
    p.add_argument("--train_noise", type=float, default=0.0, help="max noise sigma (0-255 scale) for noise-aware training (0 = off)")
    for k in DEFAULT_W: p.add_argument(f"--w_{k}", type=float, default=DEFAULT_W[k])
    a = p.parse_args()
    train(a.epochs, E=a.E, name=a.name, w={k: getattr(a, f"w_{k}") for k in DEFAULT_W},
          exdark_n=a.exdark_n, train_noise=a.train_noise)
