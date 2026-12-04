#!/usr/bin/env python3
"""Train the CNN classifier on the expanded synthetic dataset and write
model/cnn.pt + model/meta.json + TRAINING_REPORT.md with REAL held-out
metrics from this run.

Dataset: rendered in memory by wastevision/dataset.py's procedural
generator (SYNTHETIC — see the honest-scope section of the report).
Train and held-out use disjoint seed ranges; held-out is never trained
on and is evaluated exactly once, after training.

Env overrides: WV_TRAIN_PER_CLASS (600), WV_TEST_PER_CLASS (150),
WV_EPOCHS (10), WV_BATCH (64), WV_LR (0.001).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wastevision.categories import CATEGORY_NAMES
from wastevision.cnn import MODEL_KIND, save_checkpoint, train_cnn
from wastevision.dataset import render_sample

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "model")

TRAIN_SEED_BASE = 202_400
TEST_SEED_BASE = 902_400


def build_split(per_class: int, seed_base: int):
    images, labels = [], []
    for ci, cat in enumerate(CATEGORY_NAMES):
        for i in range(per_class):
            images.append(render_sample(cat, seed_base + ci * 10_000 + i))
            labels.append(ci)
    return images, labels


def main():
    n_train = int(os.environ.get("WV_TRAIN_PER_CLASS", "600"))
    n_test = int(os.environ.get("WV_TEST_PER_CLASS", "150"))
    epochs = int(os.environ.get("WV_EPOCHS", "10"))
    batch = int(os.environ.get("WV_BATCH", "64"))
    lr = float(os.environ.get("WV_LR", "0.001"))

    print(f"rendering {n_train * 4} train + {n_test * 4} held-out images...")
    Xtr, ytr = build_split(n_train, TRAIN_SEED_BASE)
    Xte, yte = build_split(n_test, TEST_SEED_BASE)

    t0 = time.time()
    metrics = train_cnn(Xtr, ytr, Xte, yte, epochs=epochs,
                        batch_size=batch, lr=lr, seed=42,
                        log=lambda m: print(m, flush=True))
    total_s = time.time() - t0
    rep = metrics["report"]
    acc = metrics["accuracy"]
    print(f"held-out accuracy: {acc:.4f}  (train time {total_s:.0f}s)")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_checkpoint(metrics["model"], os.path.join(MODEL_DIR, "cnn.pt"))
    meta = {"model_kind": MODEL_KIND, "classes": CATEGORY_NAMES,
            "held_out_accuracy": round(acc, 4), "input_size": 64,
            "n_train": metrics["n_train"], "n_test": metrics["n_test"],
            "epochs": epochs,
            "fallback": "sklearn-random-forest bundle (model.pkl) if CNN "
                        "weights/torch are unavailable"}
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    cm = metrics["confusion"]
    lines = [
        "# Training Report — BioSwachta Waste Vision (CNN)",
        "",
        f"- Model: PyTorch CNN (`wastevision/cnn.py`) — 3 conv blocks "
        f"(32/64/128) + FC head, ~100k params, input 64x64",
        f"- Training images: {metrics['n_train']} (synthetic, procedurally "
        f"generated, light augmentation: flips / rotation / brightness)",
        f"- Held-out test images: {metrics['n_test']} (synthetic, disjoint "
        f"seed range, never trained on)",
        f"- Epochs: {epochs} · batch {batch} · Adam lr {lr} · "
        f"train time {total_s:.0f}s on CPU",
        f"- **Held-out accuracy: {acc:.4f} ({acc * 100:.1f}%)**",
        "",
        "## Per-class results (held-out)",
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
        "- Primary: this CNN (`model/cnn.pt`, meta.json model_kind "
        "`cnn-pytorch`); response probabilities are its softmax output.",
        "- Fallback: the previous RandomForest bundle (`model.pkl`, held-out "
        "1.0000 on the smaller 64-image synthetic set) is used automatically "
        "only if the CNN weights or torch are unavailable.",
        "- The tiny-LLM identification layer (`wastevision/identifier.py`) "
        "only verbalises the CNN verdict; it never changes the category.",
        "",
        "## Honest scope",
        "",
        "These numbers are measured on SYNTHETIC demo data rendered with "
        "known visual traits per category. They prove the CNN pipeline "
        "(generate -> train -> evaluate -> serve) works end to end. They "
        "say nothing about accuracy on real waste photos — that requires "
        "the production path: training/fine-tuning on real pickup photos "
        "labelled by collectors, which this service is collecting via "
        "`/api/pickups`.",
        "",
    ]
    with open(os.path.join(BASE, "TRAINING_REPORT.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote model/cnn.pt, model/meta.json, TRAINING_REPORT.md")


if __name__ == "__main__":
    main()
