import torch
import torch.nn.functional as F

def spatial_loss(enh, org, pool=4):
    """Keep local contrast: neighbour differences of the output should match the input's."""
    e = F.avg_pool2d(enh.mean(1, keepdim=True), pool)
    o = F.avg_pool2d(org.mean(1, keepdim=True), pool)

    def diffs(t):  # differences towards left, right, up, down neighbours
        return [t[:, :, :, :-1] - t[:, :, :, 1:], t[:, :, :, 1:] - t[:, :, :, :-1],
                t[:, :, :-1, :] - t[:, :, 1:, :], t[:, :, 1:, :] - t[:, :, :-1, :]]

    return sum(((de.abs() - do.abs()) ** 2).mean() for de, do in zip(diffs(e), diffs(o)))

# def exposure_loss(enh, E=0.6, patch=16):
#     """Average intensity of each 16x16 patch should be close to E."""
#     m = F.avg_pool2d(enh.mean(1, keepdim=True), patch)
#     return ((m - E) ** 2).mean()
def exposure_loss(enh, E=0.6, patch=16):
    m = F.avg_pool2d(enh.mean(1, keepdim=True), patch)
    return (m - E).abs().mean()                      # paper Eq. 5: absolute distance

def color_loss(enh):
    """Gray-world: the mean of R, G and B should be similar, to avoid colour casts."""
    r, g, b = enh.mean((2, 3)).chunk(3, dim=1)
    return ((r - g) ** 2 + (r - b) ** 2 + (g - b) ** 2).mean()

# def tv_loss(A):
#     """Smooth curve-parameter maps (illumination smoothness)."""
#     dh = (A[:, :, 1:, :] - A[:, :, :-1, :]) ** 2
#     dw = (A[:, :, :, 1:] - A[:, :, :, :-1]) ** 2
#     return 2 * (dh.mean() + dw.mean())
def tv_loss(A, n_iter=8):
    # paper Eq. 7: square of (|dx| + |dy|), summed over channels, averaged over the N iterations
    dx = (A[:, :, 1:, :] - A[:, :, :-1, :]).abs()[:, :, :, :-1]   # crop both to (H-1, W-1)
    dy = (A[:, :, :, 1:] - A[:, :, :, :-1]).abs()[:, :, :-1, :]
    return ((dx + dy) ** 2).sum(dim=1).mean() / n_iter

DEFAULT_W = {"spa": 1.0, "exp": 10.0, "col": 5.0, "tv": 200.0}

def total_loss(enh, org, A, w=DEFAULT_W, E=0.6):
    parts = {
        "spa": w["spa"] * spatial_loss(enh, org),
        "exp": w["exp"] * exposure_loss(enh, E=E),
        "col": w["col"] * color_loss(enh),
        "tv":  w["tv"] * tv_loss(A),
    }
    return sum(parts.values()), parts   # parts are returned so each term can be logged

if __name__ == "__main__":
    from data import LOLDataset
    from model import DCENet
    from torch.utils.data import DataLoader
    x = next(iter(DataLoader(LOLDataset(split="train"), batch_size=4)))
    enh, A = DCENet()(x)
    total, parts = total_loss(enh, x, A)
    print("total:", total.item())
    print({k: round(v.item(), 5) for k, v in parts.items()})
