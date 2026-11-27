# BioSwachta Waste Vision

A waste-segregation vision service for [BioSwachta](https://ozomin.in):
a collector photographs waste at pickup, the service suggests a category
with handling guidance, the collector confirms or corrects it, and every
verified pickup builds the housing society's **segregation score**.

Standalone module — the BioSwachta collector app calls it over HTTP.
Nothing here modifies the main BioSwachta apps.

## Honest scope — read this first

**The classifier is a baseline trained on synthetic demo data.** It is not
a production waste-recognition model and its accuracy numbers do not
describe real-world performance.

- Features: hand-crafted colour/texture statistics (HSV histograms, edge
  density, texture, highlight/warning-colour fractions) from Pillow + numpy.
- Model: a small scikit-learn RandomForest (numpy nearest-centroid fallback
  if sklearn is unavailable).
- Training data: procedurally generated images (`wastevision/dataset.py`),
  each category rendered with known visual traits. Held-out results are in
  [TRAINING_REPORT.md](TRAINING_REPORT.md), measured on that synthetic data.
- **Production path:** a CNN (e.g. a fine-tuned MobileNet/EfficientNet)
  trained on real pickup photos. This service is already collecting exactly
  the labels that model will need — every pickup recorded through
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

./venv/bin/python scripts/generate_dataset.py   # synthetic demo dataset
./venv/bin/python scripts/train_model.py        # writes model/ + TRAINING_REPORT.md
./venv/bin/uvicorn wastevision.app:app --port 8770
```

(`uvicorn` is in requirements.txt for local runs.)

## API

- `POST /api/classify` — multipart field `image`. Returns `category`,
  `confidence`, `probabilities`, `guidance` (stream, action, instruction),
  `low_confidence`, `needs_collector_confirmation`, `model_kind`.
  Errors: empty upload `400`, image over 5 MB `413`, unreadable image `422`
  — all as structured JSON `{"error": {"code", "message"}}`.
- `POST /api/pickups` — `{"society_id", "category", "collector_confirmed_correct"}`.
  Returns the record and the society's updated score.
- `GET /api/score/{society_id}` — `{total_pickups, correct, incorrect,
  segregation_score_pct, by_category}`. Score is `null` until a society has
  pickups (no data is not a zero score).
- `GET /api/health`

Env overrides: `MODEL_DIR`, `LEDGER_PATH`, `MAX_IMAGE_BYTES`.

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
  classifier (train/predict), score ledger, FastAPI app.
- `web/dashboard.html` — the dashboard page served at `GET /`;
  `docs/dashboard.png` — a screenshot of it running.
- `scripts/` — dataset generation + training entry points.
- `model/` — trained baseline bundle (small, committed on purpose).
- `data/samples/` — a few synthetic sample images. The full generated
  dataset under `data/dataset/` is gitignored and reproducible from
  `scripts/generate_dataset.py`.
- `TRAINING_REPORT.md` — real held-out metrics from the training run.

## License

MIT © 2026 Shivam Yadav
