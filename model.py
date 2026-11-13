import torch
import torch.nn as nn

class DCENet(nn.Module):
    def __init__(self, c=32, n_iter=8):
        super().__init__()
        self.n_iter = n_iter
        conv = lambda i, o: nn.Conv2d(i, o, 3, 1, 1)
        self.c1, self.c2, self.c3, self.c4 = conv(3, c), conv(c, c), conv(c, c), conv(c, c)
        self.c5, self.c6 = conv(c * 2, c), conv(c * 2, c)
        self.c7 = conv(c * 2, 3 * n_iter)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.relu(self.c1(x))
        x2 = self.relu(self.c2(x1))
        x3 = self.relu(self.c3(x2))
        x4 = self.relu(self.c4(x3))
        x5 = self.relu(self.c5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.c6(torch.cat([x2, x5], 1)))
        A = torch.tanh(self.c7(torch.cat([x1, x6], 1)))   # curve parameter maps

        enhanced = x
        for a in torch.split(A, 3, dim=1):                 # one curve step per 3 maps
            enhanced = enhanced + a * (enhanced ** 2 - enhanced)
        return enhanced, A

if __name__ == "__main__":
    from data import LOLDataset
    from torch.utils.data import DataLoader
    x = next(iter(DataLoader(LOLDataset(split="train"), batch_size=4)))
    model = DCENet()
    out, A = model(x)
    print("in:", x.shape, "out:", out.shape, "A:", A.shape)
    print("params:", sum(p.numel() for p in model.parameters()))
