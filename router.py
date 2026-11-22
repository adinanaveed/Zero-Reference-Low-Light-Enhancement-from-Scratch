"""Random Forest 'router': looks at global image features and predicts the darkness/noise regime."""
import os, glob, random, argparse
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from regimes import build_dataset, load_rgb, regime_name, N_REGIMES, NOISE_SIGMAS
from features import extract_features, FEATURE_NAMES

DATA = "/content/drive/MyDrive/lowlight_project/data"
OUT = "/content/drive/MyDrive/lowlight_project/outputs"
MODEL_PATH = f"{OUT}/router.joblib"


def well_lit_paths(n_coco=500):
    lol = sorted(glob.glob(f"{DATA}/LOL/our485/high/*.png"))
    coco = sorted(glob.glob(f"{DATA}/COCO/val2017/*.jpg"))[:n_coco]
    return lol + coco


def exdark_paths(n=100, seed=0):
    paths = []
    for dp, _, fn in os.walk(f"{DATA}/ExDark/images"):
        if "__MACOSX" in dp:
            continue
        paths += [os.path.join(dp, f) for f in fn
                  if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("._")]
    random.Random(seed).shuffle(paths)
    return paths[:n]


def load_router(path=MODEL_PATH):
    return joblib.load(path)


def predict_regime(rf, img):
    """img: RGB float32 in [0,1] resized to 256x256. Returns (label, probability vector)."""
    p = rf.predict_proba(extract_features(img)[None])[0]
    return int(rf.classes_[p.argmax()]), p


def real_image_check(rf, paths, title):
    labels = []
    for p in paths:
        img = load_rgb(p)
        if img is not None:
            labels.append(predict_regime(rf, img)[0])
    counts = np.bincount(labels, minlength=N_REGIMES)
    print(f"\nPredicted regimes on {len(labels)} real {title} images:")
    for k in range(N_REGIMES):
        if counts[k]:
            print(f"  {k} {regime_name(k):28s} {counts[k]}")


def main(n_coco=500, trees=200):
    paths = well_lit_paths(n_coco)
    assert paths, f"No well-lit images found under {DATA}"
    random.Random(0).shuffle(paths)
    cut = int(0.8 * len(paths))          # split by SOURCE image so no image is in both sets
    print(f"{len(paths)} source images -> {cut} train / {len(paths) - cut} test (x9 regimes each)")

    Xtr, ytr = build_dataset(paths[:cut], seed=0)
    Xte, yte = build_dataset(paths[cut:], seed=1)

    rf = RandomForestClassifier(n_estimators=trees, random_state=0, n_jobs=-1)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)

    print(f"\nTest accuracy (9 regimes): {accuracy_score(yte, pred):.3f}")
    print(f"Darkness-level accuracy:   {accuracy_score(yte // 3, pred // 3):.3f}")
    print(f"Noise-level accuracy:      {accuracy_score(yte % 3, pred % 3):.3f}")
    print("\nConfusion matrix (rows = true regime, columns = predicted):")
    print(confusion_matrix(yte, pred))
    print("\nTop features:")
    for i in np.argsort(rf.feature_importances_)[::-1][:8]:
        print(f"  {FEATURE_NAMES[i]:12s} {rf.feature_importances_[i]:.3f}")

    os.makedirs(OUT, exist_ok=True)
    joblib.dump(rf, MODEL_PATH)
    print(f"\nSaved router to {MODEL_PATH}")

    real_image_check(rf, sorted(glob.glob(f"{DATA}/LOL/eval15/low/*.png")), "LOL low-light")
    real_image_check(rf, exdark_paths(100), "ExDark")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_coco", type=int, default=500)
    ap.add_argument("--trees", type=int, default=200)
    a = ap.parse_args()
    main(a.n_coco, a.trees)
