#!/usr/bin/env python3
"""Train v6: v4 recipe + real-world scene expansion, hazardous-first.

Adds web-harvested scene photos (datasets/scenes + datasets/scenes2,
labels from search subject, leak-guarded against every test set):
- hazardous grows beyond batteries: drums, medical waste, e-waste,
  paint/oil/pesticide containers, cylinders, tubes, asbestos...
- scene files are split per class (seed 37): 80% train (oversampled:
  hazardous x3, others x2), 20% stay held out as the scene test,
  scored separately after training.
The 986-photo seed-11 held-out slice remains the headline judge and is
never trained on. Recipe otherwise = v4: full pools, wet/haz x2,
160px, unfreeze from block 6, 16 epochs, lr 4e-4.
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from wastevision.categories import CATEGORY_NAMES
from wastevision.cnn import (IMAGENET_MEAN, IMAGENET_STD, MODEL_KIND,
                             build_backbone_model, preprocess,
                             save_checkpoint, train_cnn)
import train_v2 as v2

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "model")
SCENE_ROOTS = [os.path.expanduser("~/workspace/datasets/scenes"),
               os.path.expanduser("~/workspace/datasets/scenes2")]
INPUT_SIZE = 160
ARCH = "mobilenet_v3"
EPOCHS = int(os.environ.get("WV_EPOCHS", "16"))


def scene_split(cat):
    files = []
    for root in SCENE_ROOTS:
        d = os.path.join(root, cat)
        if os.path.isdir(d):
            files += [os.path.join(d, f) for f in sorted(os.listdir(d))
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    rng = random.Random(37)
    rng.shuffle(files)
    n_test = max(2, int(len(files) * 0.2))
    return files[n_test:], files[:n_test]


def main():
    Xtr, ytr, Xte, yte = [], [], [], []
    scene_test = []  # (PIL image, class idx)
    for cat in CATEGORY_NAMES:
        files = v2.collect(cat)
        rng = random.Random(11)
        rng.shuffle(files)
        n_test = min(300, int(len(files) * 0.2))
        test_files, train_files = files[:n_test], files[n_test:]
        ci = CATEGORY_NAMES.index(cat)
        reps = 2 if cat in ("wet", "hazardous") else 1
        for _ in range(reps):
            Xtr += [v2.load_img(f) for f in train_files]
            ytr += [ci] * len(train_files)
        Xte += [v2.load_img(f) for f in test_files]
        yte += [ci] * len(test_files)

        strain, stest = scene_split(cat)
        sreps = 3 if cat == "hazardous" else 2
        for _ in range(sreps):
            Xtr += [v2.load_img(f) for f in strain]
            ytr += [ci] * len(strain)
        scene_test += [(v2.load_img(f), ci) for f in stest]
        print(f"{cat}: pool train {len(train_files)}x{reps} test "
              f"{len(test_files)} | scenes train {len(strain)}x{sreps} "
              f"scene-test {len(stest)}", flush=True)

    def factory():
        net = build_backbone_model(ARCH, pretrained=True)
        for blk in list(net.features.children())[:6]:
            for p in blk.parameters():
                p.requires_grad = False
        return net

    t0 = time.time()
    metrics = train_cnn(Xtr, ytr, Xte, yte, epochs=EPOCHS, batch_size=64,
                        lr=0.0004, seed=42,
                        log=lambda m: print(m, flush=True),
                        model_factory=factory, input_size=INPUT_SIZE,
                        mean=IMAGENET_MEAN, std=IMAGENET_STD)
    total_s = time.time() - t0
    acc = metrics["accuracy"]
    print(f"v6 held-out accuracy (same 986): {acc:.4f} ({total_s:.0f}s)")

    model = metrics["model"]
    sc = sum(int(model(preprocess(img, INPUT_SIZE, IMAGENET_MEAN,
                                   IMAGENET_STD).unsqueeze(0)
                      ).argmax(1).item() == ci)
             for img, ci in scene_test) if scene_test else 0
    scene_acc = sc / max(1, len(scene_test))
    print(f"scene held-out accuracy: {scene_acc:.4f} "
          f"({sc}/{len(scene_test)})")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_checkpoint(model, os.path.join(MODEL_DIR, "cnn.pt"),
                    arch=ARCH, input_size=INPUT_SIZE,
                    mean=IMAGENET_MEAN, std=IMAGENET_STD)
    meta = {"model_kind": MODEL_KIND, "classes": CATEGORY_NAMES,
            "held_out_accuracy": round(acc, 4),
            "scene_held_out_accuracy": round(scene_acc, 4),
            "held_out_data": "real photos only (TrashNet + Garbage "
                             "Classification 12-class), seed-11 held-out "
                             "slice, never trained on",
            "input_size": INPUT_SIZE, "arch": ARCH,
            "n_train": metrics["n_train"], "n_test": metrics["n_test"],
            "epochs": EPOCHS,
            "training_data": "real photos: TrashNet + Garbage 12-class "
                             "full pools (wet/haz x2) + ~200 harvested "
                             "real-world scene photos (hazardous x3, "
                             "others x2; drums/medical/e-waste/chemical "
                             "containers added to hazardous)",
            "fallback": "sklearn-random-forest bundle (model.pkl) if CNN "
                        "weights/torch are unavailable"}
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    rep, cm = metrics["report"], metrics["confusion"]
    lines = [
        "# Training Report — BioSwachta Waste Vision (CNN v6)",
        "",
        "- Model: MobileNetV3-Small (ImageNet pretrained), unfrozen from "
        "block 6, fine-tuned at 160x160",
        f"- Training images: {metrics['n_train']} — v4's full real-photo "
        "pools plus ~200 harvested real-world scene photos (hazardous "
        "expanded beyond batteries: drums, medical waste, e-waste, "
        "paint/oil/pesticide containers, cylinders)",
        f"- Held-out test images: {metrics['n_test']} — the same seed-11 "
        "slice every version is judged on, never trained on",
        f"- Scene held-out: {len(scene_test)} harvested scene photos, "
        "never trained on",
        f"- Epochs: {EPOCHS} · batch 64 · Adam lr 0.0004 · "
        f"train time {total_s:.0f}s on CPU",
        f"- **Held-out accuracy (real photos): {acc:.4f} "
        f"({acc*100:.1f}%)**",
        f"- **Scene held-out accuracy: {scene_acc:.4f} "
        f"({sc}/{len(scene_test)})**",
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
        "Scene photos were harvested from public web image search by "
        "subject; their labels are noisier than the curated datasets. "
        "Scene held-out above and fresh-web tests are the honest guide "
        "to field performance; the 986-photo held-out measures "
        "dataset-style photos.",
        "",
        "Sources: TrashNet (MIT) · Garbage Classification 12-class (HF) "
        "· scene photos via public image search, 2026-12-04/05.",
        "",
    ]
    with open(os.path.join(BASE, "TRAINING_REPORT.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote model/cnn.pt, model/meta.json, TRAINING_REPORT.md")


if __name__ == "__main__":
    main()
