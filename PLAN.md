# BioSwachta Waste Vision — Plan (2026-11-28)

## Examine
- BioSwachta today (`~/workspace/swachta-app/`, read-only glance): consumer Expo
  app (`app/`), collector app (`collector-app/`), console, warehouse, backend.
  Collectors verify waste at pickup; segregation today is manual.
- This project is a **standalone module** the collector app can call over HTTP.
  Nothing in `swachta-app/` is modified.
- Stack available: Python 3.12, Pillow + numpy present system-wide;
  scikit-learn 1.9.1 + FastAPI install cleanly in a project venv (verified).

## Product
A waste-segregation vision service: photo in → category + guidance out, and a
per-society segregation score built from collector-verified pickups.

Categories (mapped to BioSwachta's Reuse / Recycle / Reduce model):
| Category | Stream | Guidance |
|---|---|---|
| wet | Compost (Reduce) | Compost it — wet/organic waste goes to composting, never landfill mix |
| dry | General (Reduce) | General dry waste — keep it dry and bagged separately |
| recyclable | Sell scrap (Recycle/Reuse) | Sell as scrap — clean plastic/metal/glass earns scrap value |
| hazardous | Special handling | Special handling — seal it, hand it to the collector separately, never mix |

## Honest baseline (no fake ML claims)
- The classifier is a **baseline**: hand-crafted image features (HSV colour
  histograms, colour moments, edge density, texture stats, highlight/dark/
  warning-colour fractions) feeding a small scikit-learn classifier
  (RandomForest; numpy nearest-centroid fallback if sklearn is unavailable).
- It is trained **only on a procedurally generated synthetic demo dataset**
  (each category rendered with known visual traits). Held-out accuracy is
  measured and reported in `TRAINING_REPORT.md` — real numbers from the run.
- Production path (README states this plainly): a CNN fine-tuned on real
  pickup photos collected (with consent) through the collector app, using the
  collector-confirmed labels this service's ledger already records.

## Build
- `wastevision/categories.py` — categories, guidance, low-confidence rule (<0.5).
- `wastevision/features.py` — image loading + feature extraction.
- `wastevision/dataset.py` — synthetic dataset generator (train/test split, seeded).
- `wastevision/classifier.py` — train / save / load / predict (sklearn + fallback).
- `wastevision/ledger.py` — JSON pickup ledger (lock + atomic write), score math.
- `wastevision/app.py` — FastAPI: `POST /api/classify` (400 empty, 413 >5 MB,
  422 corrupt), `POST /api/pickups`, `GET /api/score/{society_id}`, `GET /api/health`.
- `scripts/generate_dataset.py`, `scripts/train_model.py` — dataset + training
  (writes `model/` + `TRAINING_REPORT.md`).
- `tests/` — pytest, fully offline (trains a small model in a fixture).
- `TESTING.md` — error + test-case checklist.

## Cycle
Build → train (record real accuracy, set the test threshold from it) → pytest →
fix → re-run until green. No commit/push (parent verifies).
