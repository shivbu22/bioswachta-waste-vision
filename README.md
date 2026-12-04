# BioSwachta Waste Vision

A waste-segregation vision service for [BioSwachta](https://ozomin.in):
a collector photographs waste at pickup, the service suggests a category
with handling guidance, the collector confirms or corrects it, and every
verified pickup builds the housing society's **segregation score**.

Standalone module — the BioSwachta collector app calls it over HTTP.
Nothing here modifies the main BioSwachta apps.

## Honest scope — read this first

**The classifier is a real CNN trained on synthetic demo data.** It is
not a production waste-recognition model and its accuracy numbers do
not describe real-world performance.

- Model: a compact PyTorch CNN (`wastevision/cnn.py`) — 3 conv blocks
  (32/64/128 channels) + a small FC head, ~100k parameters, 64×64 input.
  Its softmax output is the `probabilities` source when serving.
- Identification line: an optional tiny-LLM layer
  (`wastevision/identifier.py`) verbalises the CNN's verdict into one
  short line (`llm_identification`). It never changes the category, and
  on any failure it falls back to a deterministic template line
  (`llm_used: false`).
- Fallback model: the previous baseline — a scikit-learn RandomForest
  on hand-crafted colour/texture features (numpy nearest-centroid if
  sklearn is unavailable) — is kept as `model/model.pkl` and used
  automatically only if the CNN weights or torch are unavailable.
- Training data: procedurally generated images (`wastevision/dataset.py`),
  each category rendered with known visual traits — 2,400 training /
  600 held-out for the CNN run. Held-out results are in
  [TRAINING_REPORT.md](TRAINING_REPORT.md), measured on that synthetic data.
- **Production path:** training/fine-tuning this CNN (or a larger one)
  on real pickup photos. This service is already collecting exactly the
  labels that training will need — every pickup recorded through
  `/api/pickups` carries the collector-confirmed verdict.

## Categories and guidance

| Category | Stream (3R) | Guidance |
|---|---|---|
| wet | Compost (Reduce) | Compost it — green bin, no plastic mixed in |
| dry | General (Reduce) | General dry waste — keep dry, bagged separately |
| recyclable | Sell scrap (Recycle/Reuse) | Rinse, keep dry, hand over as scrap |
| hazardous | Special handling | Seal it, hand to the collector separately, never mix |

When the classifier's confidence is **below 0.5**, the response sets
`low_confidence: true` and `needs_collector_confirmation: true` — the app
must ask the collector to confirm the category by eye.

## Run

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
# torch (CPU wheel — see the note in requirements.txt):
./venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

./venv/bin/python scripts/train_cnn.py          # CNN: writes model/cnn.pt + meta.json + TRAINING_REPORT.md
./venv/bin/python scripts/generate_dataset.py   # synthetic demo dataset (for the RF baseline)
./venv/bin/python scripts/train_model.py        # RF baseline fallback bundle (model/model.pkl)
./venv/bin/uvicorn wastevision.app:app --port 8770
```

(`uvicorn` is in requirements.txt for local runs.)

## API

- `POST /api/classify` — multipart field `image`. Returns `category`,
  `confidence`, `probabilities`, `guidance` (stream, action, instruction),
  `low_confidence`, `needs_collector_confirmation`, `model_kind`
  (`cnn-pytorch` when the CNN is serving), plus `llm_identification`
  (one-line identification from the tiny-LLM layer, or its template
  fallback) and `llm_used` (whether the LLM actually produced it).
  Errors: empty upload `400`, image over 5 MB `413`, unreadable image `422`
  — all as structured JSON `{"error": {"code", "message"}}`.
- `POST /api/pickups` — `{"society_id", "category", "collector_confirmed_correct"}`.
  Returns the record and the society's updated score.
- `GET /api/score/{society_id}` — `{total_pickups, correct, incorrect,
  segregation_score_pct, by_category}`. Score is `null` until a society has
  pickups (no data is not a zero score).
- `GET /api/health`

Env overrides: `MODEL_DIR`, `LEDGER_PATH`, `MAX_IMAGE_BYTES`.
Tiny-LLM layer: `LLM_API_URL` (default `http://127.0.0.1:11434/v1`),
`LLM_MODEL` (default `qwen2.5:1.5b-instruct`),
`LLM_IDENTIFY_ENABLED` (default `1`; `0` disables the LLM call and the
template line is always used).

## Dashboard

A single-page dashboard is served at `GET /` once the service is running
(`web/dashboard.html`, no build step):

- **Classify a photo** — click or drop an image onto the circular upload
  target; the suggested category, confidence and handling guidance come
  straight from `/api/classify`. Low-confidence results show a
  "confirm with the collector" prompt. Eight bundled sample images are
  offered as one-tap pills (served read-only from `data/samples/` under
  `/samples`), and API errors (empty / over 5 MB / unreadable image) are
  shown as calm inline messages.
- **Society segregation score** — enter a society ID to see its score from
  `/api/score/{society_id}`, with per-category pickup counts. A society
  with no pickups shows "No pickups yet", never a 0% score.

![Waste Vision dashboard](docs/dashboard.png)

The screenshot above was taken against the live service: a bundled wet
sample classified at 98.5% confidence, and the score for a demo society
whose pickups were recorded through `/api/pickups` for the capture.

## Tests

```bash
./venv/bin/python -m pytest tests/ -q
```

Fully offline: the suite generates a small synthetic dataset, trains a real
model in a fixture, and exercises features, training, prediction, the score
ledger and the API error paths. See [TESTING.md](TESTING.md).

## Files

- `wastevision/` — categories/guidance, features, dataset generator,
  CNN (`cnn.py`), classifier (CNN-first predict + RF train), tiny-LLM
  identifier (`identifier.py`), score ledger, FastAPI app.
- `web/dashboard.html` — the dashboard page served at `GET /`;
  `docs/dashboard.png` — a screenshot of it running.
- `scripts/` — dataset generation + training entry points
  (`train_cnn.py` for the CNN, `train_model.py` for the RF baseline).
- `model/` — trained bundles (small, committed on purpose): the CNN weights ship as `cnn.pt.b64` (base64 text, because the push channel cannot carry binary files) and are unpacked to `cnn.pt` automatically on first load; `model.pkl` is the RandomForest fallback bundle
  (primary) + `meta.json`, and `model.pkl` (RandomForest fallback).
- `data/samples/` — a few synthetic sample images. The full generated
  dataset under `data/dataset/` is gitignored and reproducible from
  `scripts/generate_dataset.py`.
- `TRAINING_REPORT.md` — real held-out metrics from the training run.

## License

MIT © 2026 Shivam Yadav
