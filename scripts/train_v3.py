#!/usr/bin/env python3
"""Train v3: v2 recipe + messy real-world SCENE photos + crop augmentation.

Adds 56 web-harvested scene photos (river/water plastic, street piles,
market food waste, chemical drums, medical waste, e-waste...) from
~/workspace/datasets/scenes/<category>/ — labels from the search subject.
Scene train photos are oversampled x4; a stratified scene held-out slice
is scored separately so the report shows scene performance on its own.

Same backbone/recipe as v2 (MobileNetV3, 128px, unfreeze from block 7,
lr 4e-4, 14 epochs) and the same dataset split (seed 11) for an honest
v2-vs-v3 comparison. _augment now includes random crops.

Env: WV_EPOCHS (14), WV_SCENE_REPEAT (4).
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
SCENES = os.path.expanduser("~/workspace/datasets/scenes")
INPUT_SIZE = 128
ARCH = "mobilenet_v3"


def main():
    epochs = int(os.environ.get("WV_EPOCHS", "14"))
    repeat = int(os.environ.get("WV_SCENE_REPEAT", "4"))

    Xtr, ytr, Xte, yte = [], [], [], []
    scene_test_idx = []
    for cat in CATEGORY_NAMES:
        files = v2.collect(cat)
        rng = random.Random(11)
        rng.shuffle(files)
        n_test = min(300, int(len(files) * 0.2))
        test_files = files[:n_test]
        train_files = files[n_test:n_test + 2200]
        ci = CATEGORY_NAMES.index(cat)
        Xtr += [v2.load_img(f) for f in train_files]
        ytr += [ci] * len(train_files)
        Xte += [v2.load_img(f) for f in test_files]
        yte += [ci] * len(test_files)

        sdir = os.path.join(SCENES, cat)
        sfiles = [os.path.join(sdir, f) for f in sorted(os.listdir(sdir))
                  if f.endswith(".jpg")]
        rng2 = random.Random(23)
        rng2.shuffle(sfiles)
        n_stest = max(1, int(len(sfiles) * 0.2))
        stest, strain = sfiles[:n_stest], sfiles[n_stest:]
        start = len(Xte)
        Xte += [v2.load_img(f) for f in stest]
        yte += [ci] * len(stest)
        scene_test_idx += list(range(start, start + len(stest)))
        for _ in range(repeat):
            Xtr += [v2.load_img(f) for f in strain]
            ytr += [ci] * len(strain)
        print(f"{cat}: dataset train {len(train_files)} test {len(test_files)}"
              f" | scenes train {len(strain)}x{repeat} test {len(stest)}",
              flush=True)

    def factory():
        net = build_backbone_model(ARCH, pretrained=True)
        for blk in list(net.features.children())[:7]:
            for p in blk.parameters():
                p.requires_grad = False
        return net

    t0 = time.time()
    metrics = train_cnn(Xtr, ytr, Xte, yte, epochs=epochs, batch_size=64,
                        lr=0.0004, seed=42,
                        log=lambda m: print(m, flush=True),
                        model_factory=factory, input_size=INPUT_SIZE,
                        mean=IMAGENET_MEAN, std=IMAGENET_STD)
    total_s = time.time() - t0
    acc = metrics["accuracy"]
    print(f"combined held-out accuracy: {acc:.4f} ({total_s:.0f}s)")

    import torch
    from wastevision.cnn import preprocess
    model = metrics["model"]
    correct = 0
    for i in scene_test_idx:
        with torch.no_grad():
            pred = model(preprocess(Xte[i], INPUT_SIZE, IMAGENET_MEAN,
                                    IMAGENET_STD).unsqueeze(0)).argmax(1).item()
        correct += int(pred == yte[i])
    scene_acc = correct / max(1, len(scene_test_idx))
    print(f"scene held-out accuracy: {scene_acc:.4f} "
          f"({correct}/{len(scene_test_idx)})")

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_checkpoint(model, os.path.join(MODEL_DIR, "cnn.pt"),
                    arch=ARCH, input_size=INPUT_SIZE,
                    mean=IMAGENET_MEAN, std=IMAGENET_STD)
    meta = {"model_kind": MODEL_KIND, "classes": CATEGORY_NAMES,
            "held_out_accuracy": round(acc, 4),
            "scene_held_out_accuracy": round(scene_acc, 4),
            "held_out_data": "real photos: TrashNet + Garbage 12-class "
                             "held-out + harvested scene held-out",
            "input_size": INPUT_SIZE, "arch": ARCH,
            "n_train": metrics["n_train"], "n_test": metrics["n_test"],
            "epochs": epochs,
            "training_data": "real photos: TrashNet + Garbage "
                             "Classification 12-class + 56 harvested "
                             "real-world scene photos (x4 oversampled)",
            "fallback": "sklearn-random-forest bundle (model.pkl) if CNN "
                        "weights/torch are unavailable"}
    with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    rep, cm = metrics["report"], metrics["confusion"]
    lines = [
        "# Training Report — BioSwachta Waste Vision (CNN v3, scenes)",
        "",
        "- Model: MobileNetV3-Small (ImageNet pretrained), fine-tuned at "
        "128x128, random-crop augmentation added",
        f"- Training images: {metrics['n_train']} — v2's real-photo mix "
        "plus 56 harvested real-world scene photos (river plastic, street "
        "piles, market waste, drums, medical/e-waste), oversampled x4",
        f"- Held-out test images: {metrics['n_test']} (real only, never "
        "trained on)",
        f"- Epochs: {epochs} · train time {total_s:.0f}s on CPU",
        f"- **Combined held-out accuracy: {acc:.4f}**",
        f"- **Scene held-out accuracy: {scene_acc:.4f} "
        f"({correct}/{len(scene_test_idx)})**",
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
        "- Primary: this CNN (`model/cnn.pt`, shipped base64-encoded as "
        "`model/cnn.pt.b64`, unpacked on first load).",
        "- Fallback: RandomForest bundle (`model.pkl`) only if the CNN "
        "weights or torch are unavailable.",
        "- The tiny-LLM identification layer only verbalises the CNN "
        "verdict; it never changes the category.",
        "",
        "## Honest scope",
        "",
        "v2 scored 95.6% on staged single-object photos but only 5/8 on a "
        "spot check of messy web pile photos. v3 adds real scene photos "
        "(harvested from the public web by subject search — labels are "
        "therefore noisier than the curated datasets) and random-crop "
        "augmentation to close that gap. Scene held-out above is the "
        "cleanest measure of scene performance; the 8-photo external spot "
        "check is reported in the repo README. Bin-side collector photos "
        "remain the long-term fix.",
        "",
        "Sources: TrashNet (MIT) · Garbage Classification 12-class (HF) · "
        "scene photos harvested via public image search, 2026-12-04.",
        "",
    ]
    with open(os.path.join(BASE, "TRAINING_REPORT.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote model/cnn.pt, model/meta.json, TRAINING_REPORT.md")


if __name__ == "__main__":
    main()
