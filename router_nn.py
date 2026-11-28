"""Neural-network router: a small MLP that reads the 17 global image features and outputs
softmax probabilities over the 9 regimes (3 darkness levels x 3 noise levels).
Compared against the Random Forest router on the same data."""
import os, glob, random, argparse
import numpy as np
import torch
import torch.nn as nn
from regimes import build_dataset, load_rgb, regime_name, N_REGIMES
from features import extract_features, FEATURE_NAMES
from router import well_lit_paths, exdark_paths, OUT, DATA

NN_PATH = f"{OUT}/router_nn.pth"
CACHE = f"{OUT}/router_data.npz"


class RouterNet(nn.Module):
    """17 features -> 64 -> 32 -> 9 scores. Hidden layers use ReLU; the output scores are turned
    into probabilities by softmax (applied in predict_proba and, inside the loss, by cross-entropy)."""
    def __init__(self, n_in=len(FEATURE_NAMES), n_out=N_REGIMES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, n_out))

    def forward(self, x):
        return self.net(x)                       # raw scores (logits)

    def predict_proba(self, x):
        return torch.softmax(self.forward(x), dim=1)   # the softmax activation


def get_data(n_coco=500):
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    paths = well_lit_paths(n_coco)
    assert paths, f"No well-lit images found under {DATA}"
    random.Random(0).shuffle(paths)
    cut = int(0.8 * len(paths))               # same split as router.py: by source image
    Xtr, ytr = build_dataset(paths[:cut], seed=0)
    Xte, yte = build_dataset(paths[cut:], seed=1)
    os.makedirs(OUT, exist_ok=True)
    np.savez(CACHE, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def load_router_nn(path=NN_PATH):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = RouterNet()
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck["mean"], ck["std"]


def nn_probs(model, mean, std, feats):
    """feats: 1-D array of 17 features -> numpy vector of 9 probabilities."""
    x = torch.from_numpy(((feats - mean) / std).astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        return model.predict_proba(x)[0].numpy()


def main(epochs=80, lr=1e-3, bs=128):
    torch.manual_seed(0)
    Xtr, ytr, Xte, yte = get_data()
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
    xtr = torch.from_numpy(((Xtr - mean) / std).astype(np.float32)); ytr_t = torch.from_numpy(ytr).long()
    xte = torch.from_numpy(((Xte - mean) / std).astype(np.float32))

    model = RouterNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()              # softmax + negative log-likelihood
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            loss = lossf(model(xtr[idx]), ytr_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if ep % 10 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                acc = (model(xte).argmax(1).numpy() == yte).mean()
            print(f"epoch {ep:3d} | train loss {tot/len(xtr):.4f} | test accuracy {acc:.3f}", flush=True)

    model.eval()
    with torch.no_grad():
        pred = model(xte).argmax(1).numpy()
    print(f"\nNeural router, test accuracy (9 regimes): {(pred == yte).mean():.3f}")
    print(f"Darkness-level accuracy: {(pred // 3 == yte // 3).mean():.3f}")
    print(f"Noise-level accuracy:    {(pred % 3 == yte % 3).mean():.3f}")
    from sklearn.metrics import confusion_matrix
    print("\nConfusion matrix (rows = true regime, columns = predicted):")
    print(confusion_matrix(yte, pred))

    # Random Forest on exactly the same data, for comparison
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    rp = rf.predict(Xte)
    print(f"\nRandom Forest, same data: 9-class {(rp == yte).mean():.3f} | "
          f"darkness {(rp // 3 == yte // 3).mean():.3f} | noise {(rp % 3 == yte % 3).mean():.3f}")

    os.makedirs(OUT, exist_ok=True)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std}, NN_PATH)
    print(f"\nSaved neural router to {NN_PATH}")

    # what does it predict for REAL images?
    for title, paths in [("LOL low-light", sorted(glob.glob(f"{DATA}/LOL/eval15/low/*.png"))),
                         ("ExDark", exdark_paths(100))]:
        labels = []
        for p in paths:
            img = load_rgb(p)
            if img is not None:
                labels.append(int(nn_probs(model, mean, std, extract_features(img)).argmax()))
        counts = np.bincount(labels, minlength=N_REGIMES)
        print(f"\nPredicted regimes on {len(labels)} real {title} images:")
        for k in range(N_REGIMES):
            if counts[k]:
                print(f"  {k} {regime_name(k):28s} {counts[k]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    main(a.epochs)
