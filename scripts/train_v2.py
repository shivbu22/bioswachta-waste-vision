#!/usr/bin/env python3
"""Train v2: ALL-REAL photos + transfer learning, target >=95% held-out.

Data (both public, freely downloadable):
  - TrashNet (MIT, github.com/garythung/trashnet), 2,527 photos
  - Garbage Classification 12-class set (Hugging Face mirror
    UdaraChamidu/Garbage-Classification-with-12-classes), ~15k photos

Mapping to Waste Vision categories:
  wet        <- biological
  hazardous  <- battery
  dry        <- paper, cardboard, trash            (both datasets)
  recyclable <- glass (all colours), metal, plastic (both datasets)
  (clothes / shoes excluded — outside the 4-category taxonomy)

Model: MobileNetV3-Small with ImageNet weights, early blocks frozen,
classifier head replaced with 4 classes, fine-tuned at 128x128.
Held-out split is stratified per class and never trained on.

Env: WV_EPOCHS (10), WV_BATCH (64), WV_LR (0.0007),
WV_TRAIN_CAP (1600), WV_TEST_CAP (300).
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image

from wastevision.categories import CATEGORY_NAMES
from wastevision.cnn import (IMAGENET_MEAN, IMAGENET_STD, MODEL_KIND,
                             build_backbone_model, save_checkpoint, train_cnn)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "model")
TRASHNET = os.path.expanduser("~/workspace/datasets/trashnet/dataset-resized")
G12 = os.path.expanduser(
    "~/workspace/datasets/garbage12/garbage_classification")

SOURCES = {
    "wet": [(G12, "biological")],
    "hazardous": [(G12, "battery")],
    "dry": [(TRASHNET, "paper"), (TRASHNET, "cardboard"),
            (TRASHNET, "trash"), (G12, "paper"), (G12, "cardboard"),
            (G12, "trash")],
    "recyclable": [(TRASHNET, "glass"), (TRASHNET, "plastic"),
                   (TRASHNET, "metal"), (G12, "brown-glass"),
                   (G12, "green-glass"), (G12, "white-glass"),
                   (G12, "metal"), (G12, "plastic")],
}
INPUT_SIZE = int(os.environ.get("WV_INPUT_SIZE", "128"))
ARCH = "mobilenet_v3"


def collect(cat):
    files = []
    for root, sub in SOURCES[cat]:
        d = os.path.join(root, sub)
        files += [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return files


def load_img(path):
    """Load downscaled: full-res photos in RAM OOM-killed the first run,
    and per-epoch augmentation on 1000px+ images is needlessly slow when
    the model input is 128px."""
    img = Image.open(path).convert("RGB")
    img.thumbnail((192, 192), Image.BILINEAR)
    return img


def main():
    epochs = int(os.environ.get("WV_EPOCHS", "10"))
    batch = int(os.environ.get("WV_BATCH", "64"))
    lr = float(os.environ.get("WV_LR", "0.0007"))
    train_cap = int(os.environ.get("WV_TRAIN_CAP", "1600"))
    test_cap = int(os.environ.get("WV_TEST_CAP", "300"))

    Xtr, ytr, Xte, yte = [], [], [], []
    for cat in CATEGORY_NAMES:
        files = collect(cat)
        rng = random.Random(11)
        rng.shuffle(files)
        n_test = min(test_cap, int(len(files) * 0.2))
        test_files = files[:n_test]
        train_files = files[n_test:n_test + train_cap]
        ci = CATEGORY_NAMES.index(cat)
        Xtr += [load_img(f) for f in train_files]
        ytr += [ci] * len(train_files)
        Xte += [load_img(f) for f in test_files]
        yte += [ci] * len(test_files)
        print(f"{cat}: pool {len(files)}  train {len(train_files)}  "
              f"held-out {len(test_files)}", flush=True)

    unfreeze_from = int(os.environ.get("WV_UNFREEZE_FROM", "9"))

    def factory():
        net = build_backbone_model(ARCH, pretrained=True)
        blocks = list(net.features.children())
        for blk in blocks[:unfreeze_from]:
            for p in blk.parameters():
                p.requires_grad = False
        return net

    t0 = time.time()
    metrics = train_cnn(Xtr, ytr, Xte, yte, epochs=epochs, batch_size=batch,
                        lr=lr, seed=42, log=lambda m: print(m, flush=True),
                        model_factory=factory, input_size=INPUT_SIZE,
                        mean=IMAGENET_MEAN, std=IMAGENET_STD)
    total_s = time.time() - t0
    acc = metrics["accuracy"]
    print(f"held-out accuracy (ALL REAL): {acc:.4f}  ({total_s:.0f}s)")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_checkpoint(metrics["model"], os.path.join(MODEL_DIR, "cnn.pt"),
                    arch=ARCH, input_size=INPUT_SIZE,
                    mean=IMAGENET_MEAN, std=IMAGENET_STD)
    meta = {"model_kind": MODEL_KIND, "classes": CATEGORY_NAMES,
            "held_out_accuracy": round(acc, 4),
            "held_out_data": "real photos only (TrashNet + Garbage "
                             "Classification 12-class)",
            "input_size": INPUT_SIZE, "arch": ARCH,
            "n_train": metrics["n_train"], "n_test": metrics["n_test"],
            "epochs": epochs,
            "training_data": "100% real photos: TrashNet (MIT) + Garbage "
                             "Classification 12-class (HF mirror); "
                             "clothes/shoes excluded",
            "fallback": "sklearn-random-forest bundle (model.pkl) if CNN "
                        "weights/torch are unavailable"}
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    rep, cm = metrics["report"], metrics["confusion"]
    lines = [
        "# Training Report — BioSwachta Waste Vision (CNN v2, all-real)",
        "",
        "- Model: MobileNetV3-Small (ImageNet pretrained), early blocks "
        "frozen, 4-class head fine-tuned at 128x128 — a CNN via transfer "
        "learning (`wastevision/cnn.py`, arch `mobilenet_v3`)",
        f"- Training images: {metrics['n_train']} — 100% REAL photos "
        "(TrashNet + Garbage Classification 12-class set)",
        f"- Held-out test images: {metrics['n_test']} — real photos only, "
        "stratified per class, never trained on",
        f"- Epochs: {epochs} · batch {batch} · Adam lr {lr} · "
        f"train time {total_s:.0f}s on CPU",
        f"- **Held-out accuracy (real photos): {acc:.4f} "
        f"({acc * 100:.1f}%)**",
        "",
        "## Per-class results (held-out, real)",
        "",
        "| Category | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for cat in CATEGORY_NAMES:
        r = rep[cat]
        lines.append(f"| {cat} | {r['precision']:.3f} | {r['recall']:.3f} | "
                     f"{r['f1-score']:.3f} | {int(r['support'])} |")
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
        "All four categories are now trained on real photos. Both datasets "
        "are mostly staged, single-object photos on plain backgrounds — "
        "not bin-side collector photos of mixed, dirty waste. Held-out "
        "accuracy measures performance on that kind of photo. Accuracy on "
        "messy real-world scenes will be lower until BioSwachta collector "
        "photos exist for fine-tuning. Clothes and shoes from the source "
        "sets were excluded (outside the 4-category taxonomy).",
        "",
        "Sources: TrashNet, MIT, github.com/garythung/trashnet · Garbage "
        "Classification 12-class, Hugging Face dataset "
        "UdaraChamidu/Garbage-Classification-with-12-classes.",
        "",
    ]
    with open(os.path.join(BASE, "TRAINING_REPORT.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote model/cnn.pt, model/meta.json, TRAINING_REPORT.md")


if __name__ == "__main__":
    main()
