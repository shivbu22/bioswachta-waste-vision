# Training Report — BioSwachta Waste Vision (CNN v2, all-real)

- Model: MobileNetV3-Small (ImageNet pretrained), early blocks frozen, 4-class head fine-tuned at 128x128 — a CNN via transfer learning (`wastevision/cnn.py`, arch `mobilenet_v3`)
- Training images: 5944 — 100% REAL photos (TrashNet + Garbage Classification 12-class set)
- Held-out test images: 986 — real photos only, stratified per class, never trained on
- Epochs: 14 · batch 64 · Adam lr 0.0004 · train time 614s on CPU
- **Held-out accuracy (real photos): 0.9564 (95.6%)**

## Per-class results (held-out, real)

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| dry | 0.942 | 0.983 | 0.962 | 300 |
| hazardous | 0.972 | 0.931 | 0.951 | 189 |
| recyclable | 0.950 | 0.953 | 0.952 | 300 |
| wet | 0.974 | 0.944 | 0.959 | 197 |

## Confusion matrix (held-out, rows = true, cols = predicted)

| true \ pred | dry | hazardous | recyclable | wet |
|---|---|---|---|---|
| dry | 295 | 1 | 3 | 1 |
| hazardous | 4 | 176 | 8 | 1 |
| recyclable | 8 | 3 | 286 | 3 |
| wet | 6 | 1 | 4 | 186 |

## Serving

- Primary: this CNN (`model/cnn.pt`, shipped base64-encoded as `model/cnn.pt.b64`, unpacked on first load).
- Fallback: RandomForest bundle (`model.pkl`) only if the CNN weights or torch are unavailable.
- The tiny-LLM identification layer only verbalises the CNN verdict; it never changes the category.

## Honest scope

All four categories are now trained on real photos. Both datasets are mostly staged, single-object photos on plain backgrounds — not bin-side collector photos of mixed, dirty waste. Held-out accuracy measures performance on that kind of photo. Accuracy on messy real-world scenes will be lower until BioSwachta collector photos exist for fine-tuning. Clothes and shoes from the source sets were excluded (outside the 4-category taxonomy).

Sources: TrashNet, MIT, github.com/garythung/trashnet · Garbage Classification 12-class, Hugging Face dataset UdaraChamidu/Garbage-Classification-with-12-classes.

## v3 experiment (2026-12-04, NOT shipped)

A v3 run added 56 harvested real-world scene photos (river plastic, street piles, market waste, chemical drums, medical/e-waste; oversampled x4) plus random-crop augmentation. Result: combined held-out 0.9468 (below v2's 0.9564) and scene held-out only 0.50 (5/10) — 56 noisy web-labelled scenes are too few to teach scene robustness, and they cost staged-photo accuracy. v2 remains the shipped model; the scene set is kept locally for a future round with far more scene data.
