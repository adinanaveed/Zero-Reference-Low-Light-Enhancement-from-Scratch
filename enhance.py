
"""Routed enhancement: the router looks at a photo and decides how much help it needs.
Three options (one per darkness level the router can recognise):
    mild dark   -> "none"   (leave the photo alone)
    medium dark -> "weak"   (Zero-DCE with a lower exposure target)
    severe dark -> "strong" (Zero-DCE with a higher exposure target)
hard mode: use the single most likely option.
soft mode: blend the three results, weighted by the router's softmax probabilities."""
from collections import Counter
import numpy as np
import cv2
import torch
from model import DCENet
from features import extract_features

OUT = "/content/drive/MyDrive/lowlight_project/outputs"
CKPTS = {"weak": f"{OUT}/E04_col20/dce_ep50.pth",      # E = 0.4, colour weight 20
         "strong": f"{OUT}/E05_col20/dce_ep50.pth"}    # E = 0.5, colour weight 20
OPTIONS = ["none", "weak", "strong"]


def darkness_probs(probs9):
    """Sum the 9 regime probabilities over the 3 noise levels -> 3 darkness probabilities.
    Regime label = darkness * 3 + noise, so reshape(3, 3) has darkness in the rows."""
    return np.asarray(probs9).reshape(3, 3).sum(axis=1)


class Enhancer:
    def __init__(self, dev=None, router="nn", ckpts=CKPTS):
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.router_type = router
        self.models = {}
        for name, path in ckpts.items():
            m = DCENet().to(self.dev)
            m.load_state_dict(torch.load(path, map_location=self.dev))
            m.eval()
            self.models[name] = m
        if router == "nn":
            from router_nn import load_router_nn, nn_probs
            self._nn, self._mean, self._std = load_router_nn()
            self._nn_probs = nn_probs
        else:
            import joblib
            from router import MODEL_PATH
            self._rf = joblib.load(MODEL_PATH)
        self.choice_counts = Counter()

    def regime_probs(self, img):
        small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)   # the router was trained at 256x256
        feats = extract_features(small)
        if self.router_type == "nn":
            return self._nn_probs(self._nn, self._mean, self._std, feats)
        p = np.zeros(9)
        p[self._rf.classes_.astype(int)] = self._rf.predict_proba(feats[None])[0]
        return p

    def _dce(self, name, img):
        t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.dev)
        with torch.no_grad():
            out = self.models[name](t)[0]
        return out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

    def option_probs(self, img):
        return darkness_probs(self.regime_probs(img))            # [p_none, p_weak, p_strong]

    def __call__(self, img, mode="hard"):
        p = self.option_probs(img)
        if mode == "hard":
            k = int(p.argmax())
            self.choice_counts[OPTIONS[k]] += 1
            return img if k == 0 else self._dce(OPTIONS[k], img)
        outs = [img, self._dce("weak", img), self._dce("strong", img)]
        return np.clip(sum(w * o for w, o in zip(p, outs)), 0, 1).astype(np.float32)


if __name__ == "__main__":
    # unit check of the probability mapping (no models needed)
    probs9 = np.zeros(9); probs9[4] = 0.6; probs9[8] = 0.4       # medium/sigma10 and severe/sigma25
    print("option probabilities [none, weak, strong] =", darkness_probs(probs9))   # expect [0, 0.6, 0.4]
