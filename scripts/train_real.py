#!/usr/bin/env python3
"""Retrain the CNN on REAL photos where a public dataset exists.

Data mix:
  - dry        <- TrashNet paper + cardboard + trash   (real photos)
  - recyclable <- TrashNet glass + plastic + metal     (real photos)
  - wet        <- procedural synthetic (dataset.py)    (no public set)
  - hazardous  <- procedural synthetic (dataset.py)    (no public set)

TrashNet: https://github.com/garythung/trashnet (MIT), 2,527 real photos.
Held-out split is stratified per class and never trained on. Metrics are
reported for the combined held-out set AND for the real-photo subset
alone, so the report never hides which classes are still synthetic.

Env: WV_TRASHNET_DIR, WV_EPOCHS (14), WV_BATCH (64), WV_LR (0.001),
WV_REAL_TRAIN_CAP (1000), WV_SYN_TRAIN (1000), WV_SYN_TEST (200).
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image

from wastevision.categories import CATEGORY_NAMES
from wastevision.cnn import MODEL_KIND, save_checkpoint, train_cnn
from wastevision.dataset import render_sample

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "model")
TRASHNET = os.environ.get(
    "WV_TRASHNET_DIR",
    os.path.expanduser("~/workspace/datasets/trashnet/dataset-resized"))

MAP = {"dry": ["paper", "cardboard", "trash"],
       "recyclable": ["glass", "plastic", "metal"]}
SYNTHETIC_CLASSES = ["wet", "hazardous"]
SYN_TRAIN_SEED = 302_400
SYN_TEST_SEED = 402_400


def load_real(cat, cap_train):
    files = []
    for sub in MAP[cat]:
        d = os.path.join(TRASHNET, sub)
        files += [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    rng = random.Random(7)
    rng.shuffle(files)
    n_test = int(len(files) * 0.2)
    test_files, train_files = files[:n_test], files[n_test:]
    train_files = train_files[:cap_train]
    ci = CATEGORY_NAMES.index(cat)
    xtr = [Image.open(f).convert("RGB") for f in train_files]
    xte = [Image.open(f).convert("RGB") for f in test_files]
    return xtr, [ci] * len(xtr), xte, [ci] * len(xte)


def load_synthetic(cat, n_train, n_test):
    ci = CATEGORY_NAMES.index(cat)
    xtr = [render_sample(cat, SYN_TRAIN_SEED + ci * 10_000 + i)
           for i in range(n_train)]
    xte = [render_sample(cat, SYN_TEST_SEED + ci * 10_000 + i)
           for i in range(n_test)]
    return xtr, [ci] * n_train, xte, [ci] * n_test


def main():
    epochs = int(os.environ.get("WV_EPOCHS", "14"))
    batch = int(os.environ.get("WV_BATCH", "64"))
    lr = float(os.environ.get("WV_LR", "0.001"))
    cap = int(os.environ.get("WV_REAL_TRAIN_CAP", "1000"))
    n_syn = int(os.environ.get("WV_SYN_TRAIN", "1000"))
    n_syn_te = int(os.environ.get("WV_SYN_TEST", "200"))

    Xtr, ytr, Xte, yte = [], [], [], []
    real_test_idx = []
    for cat in CATEGORY_NAMES:
        if cat in MAP:
            a, b, c, d = load_real(cat, cap)
            start = len(Xte)
            real_test_idx += list(range(start, start + len(c)))
        else:
            a, b, c, d = load_synthetic(cat, n_syn, n_syn_te)
        Xtr += a; ytr += b; Xte += c; yte += d
        print(f"{cat}: train {len(a)}  held-out {len(c)}", flush=True)

    t0 = time.time()
    metrics = train_cnn(Xtr, ytr, Xte, yte, epochs=epochs, batch_size=batch,
                        lr=lr, seed=42, log=lambda m: print(m, flush=True))
    total_s = time.time() - t0
    acc = metrics["accuracy"]
    print(f"combined held-out accuracy: {acc:.4f} ({total_s:.0f}s)")

    # Real-photo-only held-out accuracy
    import torch
    from wastevision.cnn import preprocess
    model = metrics["model"]
    correct = 0
    for i in real_test_idx:
        with torch.no_grad():
            pred = model(preprocess(Xte[i]).unsqueeze(0)).argmax(dim=1).item()
        correct += int(pred == yte[i])
    real_acc = correct / max(1, len(real_test_idx))
    print(f"real-photo held-out accuracy: {real_acc:.4f} "
          f"({correct}/{len(real_test_idx)})")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_checkpoint(model, os.path.join(MODEL_DIR, "cnn.pt"))
    meta = {"model_kind": MODEL_KIND, "classes": CATEGORY_NAMES,
            "held_out_accuracy": round(acc, 4),
            "held_out_real_accuracy": round(real_acc, 4),
            "input_size": 64,
            "n_train": metrics["n_train"], "n_test": metrics["n_test"],
            "epochs": epochs,
            "training_data": "TrashNet real photos for dry+recyclable; "
                             "procedural synthetic for wet+hazardous",
            "fallback": "sklearn-random-forest bundle (model.pkl) if CNN "
                        "weights/torch are unavailable"}
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    rep, cm = metrics["report"], metrics["confusion"]
    lines = [
        "# Training Report — BioSwachta Waste Vision (CNN, real-data round)",
        "",
        "- Model: PyTorch CNN (`wastevision/cnn.py`) — 3 conv blocks "
        "(32/64/128) + FC head, ~100k params, input 64x64",
        f"- Training images: {metrics['n_train']} — TrashNet REAL photos "
        "for dry (paper/cardboard/trash) and recyclable (glass/plastic/"
        "metal); procedural synthetic for wet and hazardous",
        f"- Held-out test images: {metrics['n_test']} (stratified, never "
        "trained on)",
        f"- Epochs: {epochs} · batch {batch} · Adam lr {lr} · "
        f"train time {total_s:.0f}s on CPU",
        f"- **Combined held-out accuracy: {acc:.4f}**",
        f"- **Real-photo held-out accuracy (dry+recyclable): "
        f"{real_acc:.4f} ({correct}/{len(real_test_idx)})**",
        "",
        "## Per-class results (held-out)",
        "",
        "| Category | Precision | Recall | F1 | Support | Data |",
        "|---|---|---|---|---|---|",
    ]
    for cat in CATEGORY_NAMES:
        r = rep[cat]
        src = "real (TrashNet)" if cat in MAP else "synthetic"
        lines.append(f"| {cat} | {r['precision']:.3f} | {r['recall']:.3f} | "
                     f"{r['f1-score']:.3f} | {int(r['support'])} | {src} |")
    lines += [
        "",
        "## Confusion matrix (held-out, rows = true, cols = predicted)",
        "",
        "| true \\ pred | " + " | ".join(CATEGORY_NAMES) + " |",
        "|---|" + "---|" * len(CATEGORY_NAMES),
    ]
    for cat, row in zip(CATEGORY_NAMES, cm):
        lines.append(f"| {cat} | " + " | ".join(str(int(v)) for v in row) + " |")
    lines += [
        "",
        "## Serving",
        "",
        "- Primary: this CNN (`model/cnn.pt`, shipped base64-encoded as "
        "`model/cnn.pt.b64`, unpacked on first load).",
        "- Fallback: RandomForest bundle (`model.pkl`) only if the CNN "
        "weights or torch are unavailable.",
        "- The tiny-LLM identification layer only verbalises the CNN "
        "verdict; it never changes the category.",
        "",
        "## Honest scope",
        "",
        "Dry and recyclable are now trained and measured on REAL photos "
        "(TrashNet, MIT, github.com/garythung/trashnet — staged product-style "
        "photos on plain backgrounds, not bin-side collector photos). Wet "
        "and hazardous are STILL trained on synthetic data — no suitable "
        "freely-downloadable public set covers them (the 10-class Garbage "
        "Classification v2 set with battery/biological is Kaggle-gated). "
        "Real-world accuracy for wet/hazardous, and for messy real-world "
        "scenes generally, still needs collector-labelled photos from "
        "BioSwachta operations.",
        "",
    ]
    with open(os.path.join(BASE, "TRAINING_REPORT.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote model/cnn.pt, model/meta.json, TRAINING_REPORT.md")


if __name__ == "__main__":
    main()
