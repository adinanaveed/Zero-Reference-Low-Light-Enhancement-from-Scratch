import os, glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

LOL_ROOT = "/content/drive/MyDrive/lowlight_project/data/LOL"

class LOLDataset(Dataset):
    def __init__(self, root=LOL_ROOT, split="train", size=256, with_gt=False):
        sub = "our485" if split == "train" else "eval15"
        self.low = sorted(glob.glob(os.path.join(root, sub, "low", "*.png")))
        self.high = sorted(glob.glob(os.path.join(root, sub, "high", "*.png")))
        self.with_gt = with_gt
        self.tf = T.Compose([T.Resize((size, size)), T.ToTensor()])  # values in [0,1]

    def __len__(self):
        return len(self.low)

    def __getitem__(self, i):
        x = self.tf(Image.open(self.low[i]).convert("RGB"))
        if self.with_gt:
            return x, self.tf(Image.open(self.high[i]).convert("RGB"))
        return x

if __name__ == "__main__":
    ds = LOLDataset(split="train")
    x = next(iter(DataLoader(ds, batch_size=8, shuffle=True)))
    print(len(ds), x.shape, x.min().item(), x.max().item(), x.mean().item())
