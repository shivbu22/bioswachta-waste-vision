#!/usr/bin/env python3
"""Train v4: push toward 99% — full data, bigger input, deeper unfreeze.

Changes vs v2 (same seed-11 split; the 986-image held-out slice is NEVER
trained on by any version — it stays the honest judge):
- train on ALL remaining pool images (no 2200 cap): ~9.7k photos
- wet/hazardous oversampled x2 (smallest pools)
- input 160px (MobileNetV3's native is 224; 128 lost detail)
- unfreeze from block 6, 16 epochs, lr 4e-4

Writes model/cnn.pt + meta.json + TRAINING_REPORT.md only via main();
the caller backs up v2 first and restores it if v4 does not win.
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wastevision.categories import CATEGORY_NAMES
from wastevision.cnn import (IMAGENET_MEAN, IMAGENET_STD, MODEL_KIND,
                             build_backbone_model, save_checkpoint, train_cnn)
import train_v2 as v2

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "model")
INPUT_SIZE = int(os.environ.get("WV_INPUT_SIZE", "160"))
ARCH = "mobilenet_v3"
EPOCHS = int(os.environ.get("WV_EPOCHS", "16"))
UNFREEZE_FROM = int(os.environ.get("WV_UNFREEZE_FROM", "6"))
OVERSAMPLE = {"wet": 2, "hazardous": 2}


def main():
    Xtr, ytr, Xte, yte = [], [], [], []
    for cat in CATEGORY_NAMES:
        files = v2.collect(cat)
        rng = random.Random(11)
        rng.shuffle(files)
        n_test = min(300, int(len(files) * 0.2))
        test_files, train_files = files[:n_test], files[n_test:]
        ci = CATEGORY_NAMES.index(cat)
        reps = OVERSAMPLE.get(cat, 1)
        for _ in range(reps):
            Xtr += [v2.load_img(f) for f in train_files]
            ytr += [ci] * len(train_files)
        Xte += [v2.load_img(f) for f in test_files]
        yte += [ci] * len(test_files)
        print(f"{cat}: train {len(train_files)}x{reps} test {len(test_files)}",
              flush=True)

    def factory():
        net = build_backbone_model(ARCH, pretrained=True)
        for blk in list(net.features.children())[:UNFREEZE_FROM]:
            for p in blk.parameters():
                p.requires_grad = False
        return net

    t0 = time.time()
    metrics = train_cnn(Xtr, ytr, Xte, yte, epochs=EPOCHS, batch_size=64,
                        lr=float(os.environ.get("WV_LR", "0.0004")), seed=42,
                        log=lambda m: print(m, flush=True),
                        model_factory=factory, input_size=INPUT_SIZE,
                        mean=IMAGENET_MEAN, std=IMAGENET_STD)
    total_s = time.time() - t0
    acc = metrics["accuracy"]
    print(f"v4 held-out accuracy (same 986): {acc:.4f} ({total_s:.0f}s)")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_checkpoint(metrics["model"], os.path.join(MODEL_DIR, "cnn.pt"),
                    arch=ARCH, input_size=INPUT_SIZE,
                    mean=IMAGENET_MEAN, std=IMAGENET_STD)
    meta = {"model_kind": MODEL_KIND, "classes": CATEGORY_NAMES,
            "held_out_accuracy": round(acc, 4),
            "held_out_data": "real photos only (TrashNet + Garbage "
                             "Classification 12-class), seed-11 held-out "
                             "slice, never trained on",
            "input_size": INPUT_SIZE, "arch": ARCH,
            "n_train": metrics["n_train"], "n_test": metrics["n_test"],
            "epochs": EPOCHS,
            "training_data": "100% real photos: TrashNet (MIT) + Garbage "
                             "Classification 12-class (HF mirror), full "
                             "pools, wet/hazardous oversampled x2; "
                             "clothes/shoes excluded",
            "fallback": "sklearn-random-forest bundle (model.pkl) if CNN "
                        "weights/torch are unavailable"}
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    rep, cm = metrics["report"], metrics["confusion"]
    lines = [
        "# Training Report — BioSwachta Waste Vision (CNN v4)",
        "",
        f"- Model: MobileNetV3-Small (ImageNet pretrained), unfrozen from "
        f"block {UNFREEZE_FROM}, fine-tuned at {INPUT_SIZE}x{INPUT_SIZE}",
        f"- Training images: {metrics['n_train']} — full real-photo pools "
        "(no cap), wet/hazardous oversampled x2",
        f"- Held-out test images: {metrics['n_test']} — the same seed-11 "
        "slice v2 was judged on, never trained on by any version",
        f"- Epochs: {EPOCHS} · batch 64 · Adam lr 0.0004 · "
        f"train time {total_s:.0f}s on CPU",
        f"- **Held-out accuracy (real photos): {acc:.4f} "
        f"({acc*100:.1f}%)**",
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
        lines.append(f"| {cat} | " + " | ".join(str(int(v)) for v in row)
                     + " |")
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
        "Held-out photos are staged, single-object dataset photos. "
        "Accuracy on messy real-world scenes is lower (see repo history: "
        "~46-62% on fresh web photos). 99% on this held-out set would "
        "still not mean 99% in the field.",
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
