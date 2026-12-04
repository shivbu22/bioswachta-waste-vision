# Training Report — BioSwachta Waste Vision (CNN v6, shipped)

- Model: MobileNetV3-Small (ImageNet pretrained), unfrozen from block 6, fine-tuned at 160x160
- Training images: 11789 — full real-photo pools plus ~200 harvested real-world scene photos (hazardous expanded beyond batteries: drums, medical waste, e-waste, paint/oil/pesticide containers, cylinders; scene train split oversampled, hazardous x3)
- Held-out test images: 986 — the same seed-11 slice every version is judged on, never trained on by any version
- Scene held-out: 48 harvested scene photos, never trained on
- Epochs: 16 · batch 64 · Adam lr 0.0004 · train time 2106s on CPU
- **Held-out accuracy (dataset photos): 0.9665 (96.6%)**
- **Scene held-out accuracy: 0.6667 (32/48)**

## Per-class results (held-out, real)

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| dry | 0.961 | 0.987 | 0.974 | 300 |
| hazardous | 0.994 | 0.926 | 0.959 | 189 |
| recyclable | 0.937 | 0.983 | 0.959 | 300 |
| wet | 1.000 | 0.949 | 0.974 | 197 |

## Confusion matrix (held-out, rows = true, cols = predicted)

| true \ pred | dry | hazardous | recyclable | wet |
|---|---|---|---|---|
| dry | 296 | 1 | 3 | 0 |
| hazardous | 3 | 175 | 11 | 0 |
| recyclable | 5 | 0 | 295 | 0 |
| wet | 4 | 0 | 6 | 187 |

## Field tests (why v6 ships over v4)

| Test | v4 | v6 |
|---|---|---|
| Held-out 986 (dataset photos) | **97.16%** | 96.65% |
| Fresh web photos (74) | 56.8% | **63.5%** |
| Hazardous fresh photos (20) | 20% | **75%** |
| Scene held-out | ~43-50% | **66.7%** |
| 8 messy pile photos | **7/8** | 6/8 |

v6 trades 0.5pt of dataset accuracy for large field gains — above all
hazardous waste (drums, medical bags, e-waste), the safety-critical
category, which v4 mostly called recyclable. Chosen by the project
owner 2026-12-05 as the shipped model.

## Serving

- Primary: this CNN (`model/cnn.pt`, shipped base64-encoded as `model/cnn.pt.b64`, unpacked on first load).
- Fallback: RandomForest bundle (`model.pkl`) only if the CNN weights or torch are unavailable.
- The tiny-LLM identification layer only verbalises the CNN verdict; it never changes the category.

## Honest scope

Scene photos were harvested from public web image search by subject; their labels are noisier than the curated datasets. Field performance (fresh web photos ~64%, scenes ~67%) remains far below dataset-photo accuracy — closing that gap needs large, properly labelled scene datasets or real collector photos, not more tuning of this data.

## Round history (all judged on the same 986 held-out photos)

- v1: from-scratch CNN on synthetic renders — 100% synthetic, 5/8 on real web photos
- v2: MobileNetV3, 5,944 real photos, 128px — 95.64%
- v3: v2 + 56 harvested scene photos + crop augmentation — 94.68%, not shipped
- v4: full pools (11,303), 160px, 16 epochs — 97.16% (best dataset score; weaker in the field)
- v5: 192px, lr 3e-4, 14 epochs — 97.06%, not shipped; flip-TTA on v4 — 96.75%, not shipped
- v6: v4 recipe + ~200 scene photos, hazardous expanded — 96.65% held-out, best field scores ← **shipped**

Sources: TrashNet, MIT, github.com/garythung/trashnet · Garbage Classification 12-class, Hugging Face dataset UdaraChamidu/Garbage-Classification-with-12-classes · scene photos via public image search, 2026-12-04/05.
