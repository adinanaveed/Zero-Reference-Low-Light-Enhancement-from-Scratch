"""Final comparison on ExDark detection (mAP@0.5): native vs. fixed enhancement vs. routed enhancement."""
import argparse, csv, os
import torch
from detect import load_samples, make_enhancers, evaluate, OUT
from enhance import Enhancer, CKPTS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--sigmas", type=int, nargs="+", default=[0, 10, 25])
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--no_rf", action="store_true", help="skip the Random Forest router")
    a = ap.parse_args()

    from ultralytics import YOLO
    cuda = torch.cuda.is_available()
    dev, yolo_dev = ("cuda", 0) if cuda else ("cpu", "cpu")

    methods = {"native": make_enhancers(CKPTS["weak"], dev)["native"],
               "fixed_weak": make_enhancers(CKPTS["weak"], dev)["zero_dce"],
               "fixed_strong": make_enhancers(CKPTS["strong"], dev)["zero_dce"]}
    nn_router = Enhancer(dev, router="nn")
    methods["router_nn_hard"] = lambda x: nn_router(x, "hard")
    methods["router_nn_soft"] = lambda x: nn_router(x, "soft")
    rf_router = None
    if not a.no_rf:
        rf_router = Enhancer(dev, router="rf")
        methods["router_rf_hard"] = lambda x: rf_router(x, "hard")

    samples = load_samples(a.n)
    assert samples, "No matching image/annotation pairs found."
    print(f"{len(samples)} ExDark images, methods: {list(methods)}")
    rows = evaluate(samples, methods, a.sigmas, YOLO(a.weights), yolo_dev)

    print("\nHard-routing choices (none / weak / strong), summed over all noise levels:")
    print("  NN router:", dict(nn_router.choice_counts))
    if rf_router:
        print("  RF router:", dict(rf_router.choice_counts))

    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/compare_router.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["noise_sigma", "method", "mAP50"]); w.writerows(rows)
    print(f"Saved {OUT}/compare_router.csv")
