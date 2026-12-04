# Training Report — BioSwachta Waste Vision (CNN)

- Model: PyTorch CNN (`wastevision/cnn.py`) — 3 conv blocks (32/64/128) + FC head, ~100k params, input 64x64
- Training images: 2400 (synthetic, procedurally generated, light augmentation: flips / rotation / brightness)
- Held-out test images: 600 (synthetic, disjoint seed range, never trained on)
- Epochs: 12 · batch 64 · Adam lr 0.001 · train time 358s on CPU
- **Held-out accuracy: 1.0000 (100.0%)**

## Per-class results (held-out)

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| dry | 1.000 | 1.000 | 1.000 | 150 |
| hazardous | 1.000 | 1.000 | 1.000 | 150 |
| recyclable | 1.000 | 1.000 | 1.000 | 150 |
| wet | 1.000 | 1.000 | 1.000 | 150 |

## Confusion matrix (held-out, rows = true, cols = predicted)

| true \ pred | dry | hazardous | recyclable | wet |
|---|---|---|---|---|
| dry | 150 | 0 | 0 | 0 |
| hazardous | 0 | 150 | 0 | 0 |
| recyclable | 0 | 0 | 150 | 0 |
| wet | 0 | 0 | 0 | 150 |

## Serving

- Primary: this CNN (`model/cnn.pt`, meta.json model_kind `cnn-pytorch`); response probabilities are its softmax output.
- Fallback: the previous RandomForest bundle (`model.pkl`, held-out 1.0000 on the smaller 64-image synthetic set) is used automatically only if the CNN weights or torch are unavailable.
- The tiny-LLM identification layer (`wastevision/identifier.py`) only verbalises the CNN verdict; it never changes the category.

## Honest scope

These numbers are measured on SYNTHETIC demo data rendered with known visual traits per category. They prove the CNN pipeline (generate -> train -> evaluate -> serve) works end to end. They say nothing about accuracy on real waste photos — that requires the production path: training/fine-tuning on real pickup photos labelled by collectors, which this service is collecting via `/api/pickups`.
