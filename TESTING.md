# Testing — BioSwachta Waste Vision

Run: `./venv/bin/python -m pytest tests/ -q` (fully offline; a small model
is trained in a fixture from generated synthetic data).

## Automated cases

### Features
- [x] Feature vector has fixed shape (45) and finite values for every category
- [x] Feature vectors differ between categories (wet vs hazardous)
- [x] `load_image` rejects garbage bytes with `InvalidImageError`

### Categories / guidance
- [x] Every category has a label, stream, action and instruction
- [x] Low-confidence rule: 0.49 → flagged, 0.50 → not flagged, 0.99 → not flagged

### Dataset + training
- [x] Generator writes the requested train/test counts per category
- [x] Training runs end to end and held-out accuracy ≥ 0.90
      (threshold set from the real full run: 1.0000 on 64 held-out synthetic
      images — see TRAINING_REPORT.md)
- [x] Predictor returns a valid category, confidence in [0, 1], guidance,
      and a low-confidence flag consistent with the 0.5 rule, for all 4 categories

### Score ledger
- [x] Empty society: total 0, score `null` (no data ≠ zero score)
- [x] Mixed correct/incorrect: 3 of 4 correct → 75.0%, per-category counts right,
      other societies not mixed in
- [x] Persistence: a second ledger instance on the same file sees prior pickups
- [x] Validation: empty society_id, unknown category, non-boolean flag all raise

### API
- [x] `POST /api/classify` happy path: 200, valid category, guidance, flag present
- [x] Empty upload → 400 `empty_image`
- [x] Corrupt/non-image upload → 422 `invalid_image`
- [x] Oversize upload → 413 `image_too_large` (limit patched small in the test)
- [x] `POST /api/pickups` + `GET /api/score/{id}` round trip: 1 correct + 1
      incorrect → 50.0%
- [x] Score for an unknown society → 200, total 0, score `null`
- [x] Pickup with an unknown category → 422
- [x] `GET /api/health` → 200 ok

## Not automated (and why)
- **Real-photo accuracy** — there is no real labelled photo set yet; that is
  the production CNN path, and no synthetic number is presented as a
  substitute for it.
- **Collector-app integration** — the Expo collector app calling this service
  on a device is a manual/integration step in the main BioSwachta repo.
- **Concurrent ledger writes under real load** — the ledger uses a lock +
  atomic replace and a persistence test covers correctness, but no load test
  is included at this scale.
