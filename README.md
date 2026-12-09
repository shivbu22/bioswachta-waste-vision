<h1 align="center">BioSwachta Waste Vision</h1>

<p align="center"><b>A waste-segregation vision service for <a href="https://ozomin.in">BioSwachta</a>: a collector photographs waste at pickup, the service suggests a category with handling guidance, the collector confirms or corrects it, and every verified pickup builds the housing society's segregation score.</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/tests-20%20passing-brightgreen" alt="20 tests passing">
  <img src="https://img.shields.io/badge/measured%20accuracy-84.6%25-orange" alt="84.6% measured combined accuracy">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License">
</p>

<p align="center"><img src="docs/dashboard.png" alt="Waste Vision dashboard" width="720"></p>

Standalone module — the BioSwachta collector app calls it over HTTP. Nothing here modifies the main BioSwachta apps.

## Honest Scope — Read This First

The classifier is a real CNN trained on real photos, judged on fixed test sets that every version is measured against. **Current measured combined accuracy is 84.6%.** The 95% target has **not** been reached, and accuracy on messy, mixed bin-side photos remains the hard case — that is stated plainly here and in `TRAINING_REPORT.md`, because a model card that hides its weak set is worse than no model card.

## Measured Accuracy (current model, v9 lineage)

| Test set | Accuracy |
|---|---|
| Held-out dataset photos | **92.9%** |
| RealWaste | **89.1%** |
| Kaggle waste dataset | **80.6%** |
| Fresh web photos (field-like) | **62.2%** |
| **Combined** | **84.6%** |
| Target | 95% — **not yet reached** |

## Key Features

- **Four-category classification** — wet, dry, recyclable, hazardous, with confidence and per-class probabilities
- **Handling guidance** — every suggestion returns the stream, action and instruction for that category
- **Human-in-the-loop by design** — low-confidence results are flagged `needs_collector_confirmation`; the collector confirms or corrects, and only verified pickups count
- **Segregation score** — verified pickups accumulate into a per-society segregation score/ledger
- **Dashboard** — a single-page UI (served at `GET /`) to classify a photo and see the suggestion, confidence and guidance
- **Fallback model** — a scikit-learn RandomForest bundle ships alongside the CNN

## How It Works

```
Collector photo ──► POST /api/classify ──► PyTorch CNN (primary)
                                                │  (RandomForest fallback)
                                                ▼
              category + confidence + probabilities + handling guidance
                                                │
                          low confidence? ──► collector confirms / corrects
                                                │
                                                ▼
                                   verified pickup ──► society segregation score
```

## API

- `POST /api/classify` — multipart field `image`. Returns `category`, `confidence`, `probabilities`, `guidance` (stream, action, instruction), `low_confidence`, `needs_collector_confirmation`, and `model_kind` (`cnn-pytorch` when the CNN is serving).

## Tech Stack

| Layer | Technology |
|---|---|
| Service | FastAPI, Uvicorn |
| Primary model | CNN (PyTorch / torchvision) |
| Fallback model | scikit-learn RandomForest |
| Imaging | Pillow, NumPy |
| Tests | pytest (20) |

## Quickstart

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
# torch (CPU wheel — see the note in requirements.txt):
./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

./venv/bin/uvicorn wastevision.app:app --port 8770   # dashboard at http://127.0.0.1:8770/
./venv/bin/python -m pytest tests/ -q                # 20 tests
```

Training and evaluation entry points live in `scripts/` (`train_v9c.py` / `train_v9d.py` for the current lineage, `eval_model.py` to score any checkpoint on every test set). The CNN weights ship in `model/` as `cnn.pt.b64` (a base64 float16 checkpoint) and are unpacked automatically on first load.

## Project Structure

```
wastevision/
  app.py          FastAPI service
  cnn.py          PyTorch CNN classifier
  classifier.py   Classification orchestration + fallback
  categories.py   Category + guidance definitions
  ledger.py       Verified-pickup ledger / segregation score
model/            Trained bundles (cnn.pt.b64 + meta.json, RF fallback)
scripts/          Training + evaluation entry points
web/              Single-page dashboard
tests/            pytest suite (20 tests)
TRAINING_REPORT.md  Full training history and honest per-set scores
```

## Status / Roadmap

- ✅ Working FastAPI service + dashboard, 20 tests passing
- ✅ Measured 84.6% combined across four fixed test sets
- 🔄 In progress: closing the gap on messy / mixed-waste field photos (62.2% on fresh web photos is the bottleneck) toward the 95% target
- The roadmap is more hard-case training data and rebalancing — not a bigger claim. Scores will be updated here only when measured.

## License

MIT — see [LICENSE](LICENSE).
