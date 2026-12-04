# BioSwachta Waste Vision

A waste-segregation vision service for [BioSwachta](https://ozomin.in):
a collector photographs waste at pickup, the service suggests a category
with handling guidance, the collector confirms or corrects it, and every
verified pickup builds the housing society's **segregation score**.

Standalone module — the BioSwachta collector app calls it over HTTP.
Nothing here modifies the main BioSwachta apps.

## Honest scope — read this first

**The classifier is a real CNN trained on real photos** (v6) — 96.6%
held-out accuracy on 986 dataset photos it never trained on (the
same test slice every version is judged on), and the strongest
field scores of any version: 63.5% on fresh web photos, 75% on
hazardous web photos, 66.7% on held-out scene photos. It is still
not a production waste-recognition model: accuracy on messy bin-side
photos of mixed waste remains well below dataset-photo accuracy.

- Model: MobileNetV3-Small (ImageNet pretrained) fine-tuned as a CNN
  via transfer learning (`wastevision/cnn.py`, arch `mobilenet_v3`,
  160×160 input). Its softmax output is the `probabilities` source
  when serving. (The earlier from-scratch CNN in the same module is
  kept for tests and as a lightweight alternative.)
- Identification line: an optional tiny-LLM layer
  (`wastevision/identifier.py`) verbalises the CNN's verdict into one
  short line (`llm_identification`). It never changes the category, and
  on any failure it falls back to a deterministic template line
  (`llm_used: false`).
- Fallback model: the previous baseline — a scikit-learn RandomForest
  on hand-crafted colour/texture features (numpy nearest-centroid if
  sklearn is unavailable) — is kept as `model/model.pkl` and used
  automatically only if the CNN weights or torch are unavailable.
- Training data (v6, `scripts/train_v6.py`): 11,789 REAL photos —
  TrashNet (MIT) + the Garbage Classification 12-class set (full
  pools, wet/hazardous oversampled ×2) plus ~200 harvested real-world
  scene photos that expand hazardous beyond batteries (drums, medical
  waste, e-waste, chemical containers) — wet = biological, dry =
  paper/cardboard/trash, recyclable = glass/metal/plastic;
  clothes/shoes excluded. Full metrics and the v1–v6 round history in
  [TRAINING_REPORT.md](TRAINING_REPORT.md).
  The v1 CNN was trained on procedurally generated synthetic images
  (`wastevision/dataset.py`, `scripts/train_cnn.py`); on a spot check
  of 8 messy web pile photos the real-data models score 5/8 — see the
  report's honest-scope section.
- **Production path:** fine-tuning on real pickup photos. This service
  is already collecting exactly the labels that training will need —
  every pickup recorded through `/api/pickups` carries the
  collector-confirmed verdict.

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

./venv/bin/python scripts/train_v6.py           # v6 CNN (current shipped model; full pools + scene photos): writes model/cnn.pt + meta.json + TRAINING_REPORT.md; needs the datasets under ~/workspace/datasets (see script header)
./venv/bin/python scripts/train_v4.py           # v4 CNN (best dataset-only score, 97.16%) — not shipped
./venv/bin/python scripts/train_v2.py           # v2 CNN (capped pools, 128px) — superseded by v4
./venv/bin/python scripts/train_cnn.py          # v1 CNN on synthetic data (historical)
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
  (`train_v6.py` for the current real-photo CNN, `train_cnn.py` for the
  v1 synthetic CNN, `train_model.py` for the RF baseline).
- `model/` — trained bundles (small, committed on purpose): the CNN weights ship as `cnn.pt.b64` (base64 text of a float16 checkpoint, because the push channel cannot carry binary files) and are unpacked to `cnn.pt` automatically on first load; `model.pkl` is the RandomForest fallback bundle
  (primary) + `meta.json`, and `model.pkl` (RandomForest fallback).
- `data/samples/` — real photos (held-out images from the training
  datasets, 2 per category) used as the dashboard's sample tags. The
  full generated synthetic dataset under `data/dataset/` is gitignored
  and reproducible from `scripts/generate_dataset.py`.
- `TRAINING_REPORT.md` — real held-out metrics from the training run.

## License

MIT © 2026 Shivam Yadav
