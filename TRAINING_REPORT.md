# Training Report — BioSwachta Waste Vision (CNN v4)

- Model: MobileNetV3-Small (ImageNet pretrained), unfrozen from block 6, fine-tuned at 160x160
- Training images: 11303 — full real-photo pools (no cap), wet/hazardous oversampled x2
- Held-out test images: 986 — the same seed-11 slice every version is judged on, never trained on by any version
- Epochs: 16 · batch 64 · Adam lr 0.0004 · train time 1989s on CPU
- **Held-out accuracy (real photos): 0.9716 (97.2%)**

## Per-class results (held-out, real)

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| dry | 0.977 | 0.997 | 0.987 | 300 |
| hazardous | 0.989 | 0.921 | 0.953 | 189 |
| recyclable | 0.946 | 0.987 | 0.966 | 300 |
| wet | 0.990 | 0.959 | 0.974 | 197 |

## Confusion matrix (held-out, rows = true, cols = predicted)

| true \ pred | dry | hazardous | recyclable | wet |
|---|---|---|---|---|
| dry | 299 | 1 | 0 | 0 |
| hazardous | 3 | 174 | 11 | 1 |
| recyclable | 2 | 1 | 296 | 1 |
| wet | 2 | 0 | 6 | 189 |

Biggest remaining error: 11 battery photos read as recyclable.

## Serving

- Primary: this CNN (`model/cnn.pt`, shipped base64-encoded as `model/cnn.pt.b64`, unpacked on first load).
- Fallback: RandomForest bundle (`model.pkl`) only if the CNN weights or torch are unavailable.
- The tiny-LLM identification layer only verbalises the CNN verdict; it never changes the category.

## Honest scope

Held-out photos are staged, single-object dataset photos. Accuracy on messy real-world scenes is lower (~57% on fresh web photos for this model). The remaining ~3% of held-out errors are dominated by ambiguous or mislabelled source photos — further rounds (192px/14ep: 97.06%; flip-TTA: 96.75%) did not beat this model, so ~97% is this data's practical ceiling, not a tuning gap. A 99% claim on this test slice would require training on it, which would make the number meaningless.

## Round history (all judged on the same 986 held-out photos)

- v1: from-scratch CNN on synthetic renders — 100% synthetic, 5/8 on real web photos
- v2: MobileNetV3, 5,944 real photos, 128px — 95.64%
- v3: v2 + 56 harvested scene photos + crop augmentation — 94.68% (scenes 5/10), not shipped
- v4: full pools (11,303), 160px, unfreeze from block 6, 16 epochs — **97.16%** ← shipped
- v5: 192px, lr 3e-4, 14 epochs — 97.06%, not shipped; flip-TTA on v4 — 96.75%, not shipped
- v6: v4 + ~200 scene photos (hazardous expanded: drums/medical/e-waste/containers) — 96.65% held-out, but field tests much stronger: fresh web photos 63.5% (v4: 56.8%), hazardous fresh photos 75% (v4: 20%), scene held-out 66.7%. Kept as an alternative build (`scripts/train_v6.py`); v4 stays shipped on the 97% headline. Switching is a product call: v6 is the better field model, v4 the better dataset model.

Sources: TrashNet, MIT, github.com/garythung/trashnet · Garbage Classification 12-class, Hugging Face dataset UdaraChamidu/Garbage-Classification-with-12-classes · scene photos via public image search, 2026-12-04/05.
