"""BioSwachta Waste Vision — FastAPI service.

  POST /api/classify   image upload -> category, confidence, guidance,
                       low-confidence flag (< 0.5: collector must confirm),
                       plus llm_identification / llm_used from the optional
                       tiny-LLM layer (template fallback, never fatal)
  POST /api/pickups    record a collector-verified pickup
  GET  /api/score/{society_id}   society segregation score
  GET  /api/health
  GET  /               dashboard (web/dashboard.html); sample images
                       are served read-only under /samples

Errors are structured JSON: empty upload 400, oversize 413, corrupt
image 422, invalid pickup payload 422.
"""
from __future__ import annotations

import os

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .classifier import Predictor
from .features import InvalidImageError, load_image
from .identifier import identify
from .ledger import ScoreLedger

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE, "model"))
LEDGER_PATH = os.environ.get("LEDGER_PATH", os.path.join(BASE, "data", "pickups.json"))
MAX_IMAGE_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))

app = FastAPI(title="BioSwachta Waste Vision")

_predictor: Predictor | None = None
ledger = ScoreLedger(LEDGER_PATH)


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor(MODEL_DIR)
    return _predictor


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message}})


@app.post("/api/classify")
async def classify(image: UploadFile = File(...)):
    raw = await image.read()
    if not raw:
        return _err(400, "empty_image", "No image data received.")
    if len(raw) > MAX_IMAGE_BYTES:
        return _err(413, "image_too_large",
                    f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.")
    try:
        img = load_image(raw)
    except InvalidImageError:
        return _err(422, "invalid_image", "The uploaded file is not a readable image.")
    try:
        result = get_predictor().predict(img)
    except FileNotFoundError:
        return _err(503, "model_missing", "Classifier model is not trained yet.")
    # Optional tiny-LLM identification line. identify() never raises and
    # falls back to a template line; the CNN category is never changed.
    try:
        text, used = identify(result)
    except Exception:  # belt and braces — classify must not fail on the LLM
        from .identifier import template_identification
        text, used = template_identification(result), False
    result["llm_identification"] = text
    result["llm_used"] = used
    return result


class PickupIn(BaseModel):
    society_id: str
    category: str
    collector_confirmed_correct: bool


@app.post("/api/pickups")
def record_pickup(payload: PickupIn):
    try:
        record = ledger.record_pickup(payload.society_id, payload.category,
                                      payload.collector_confirmed_correct)
    except ValueError as exc:
        return _err(422, "invalid_pickup", str(exc))
    return {"ok": True, "record": record, "score": ledger.score(payload.society_id.strip())}


@app.get("/api/score/{society_id}")
def get_score(society_id: str):
    return ledger.score(society_id)


@app.get("/api/health")
def health():
    import json
    model_kind = None
    meta_path = os.path.join(MODEL_DIR, "meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                model_kind = json.load(f).get("model_kind")
        except (ValueError, OSError):
            model_kind = None
    trained = (os.path.exists(os.path.join(MODEL_DIR, "cnn.pt"))
               or os.path.exists(os.path.join(MODEL_DIR, "model.pkl")))
    return {"ok": True, "model_trained": trained, "model_kind": model_kind,
            "max_image_mb": MAX_IMAGE_BYTES // (1024 * 1024)}


@app.exception_handler(ValueError)
async def _value_error(_: Request, exc: ValueError):
    return _err(422, "invalid_request", str(exc))


# --- Dashboard (static) ---------------------------------------------------
# One self-contained page at web/dashboard.html, served at GET /. The
# bundled demo sample images are mounted read-only at /samples so the
# dashboard can offer one-tap "try a sample" classification.
WEB_DIR = os.path.join(BASE, "web")
SAMPLES_DIR = os.path.join(BASE, "data", "samples")


@app.get("/")
def dashboard():
    return FileResponse(os.path.join(WEB_DIR, "dashboard.html"))


if os.path.isdir(SAMPLES_DIR):
    app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")
