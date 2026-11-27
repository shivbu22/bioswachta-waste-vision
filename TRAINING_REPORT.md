# Training Report — BioSwachta Waste Vision (baseline)

- Model: sklearn-random-forest on hand-crafted colour/texture features
- Training images: 192 (synthetic, procedurally generated)
- Held-out test images: 64 (synthetic, separate seeds)
- **Held-out accuracy: 1.0000 (100.0%)**

## Per-class results (held-out)

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| wet | 1.000 | 1.000 | 1.000 | 16 |
| dry | 1.000 | 1.000 | 1.000 | 16 |
| recyclable | 1.000 | 1.000 | 1.000 | 16 |
| hazardous | 1.000 | 1.000 | 1.000 | 16 |

## Honest scope

These numbers are measured on SYNTHETIC demo data rendered with known visual traits per category. They prove the pipeline (features -> train -> serve -> verify) works end to end. They say nothing about accuracy on real waste photos — that requires the production path: a CNN fine-tuned on real pickup photos labelled by collectors.
