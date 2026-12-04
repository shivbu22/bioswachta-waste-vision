import io
import os

import numpy as np
import pytest
from PIL import Image

from wastevision.categories import CATEGORY_NAMES, guidance_for, is_low_confidence
from wastevision.classifier import Predictor
from wastevision.dataset import generate_dataset, render_sample
from wastevision.features import FEATURE_DIM, InvalidImageError, extract_features, load_image
from wastevision.ledger import ScoreLedger
from tests.conftest import png_bytes

# Threshold set from the real full training run (held-out accuracy 1.0000 on
# 64 synthetic test images, see TRAINING_REPORT.md). The smaller fixture
# training set must still clear 0.90.
ACCURACY_THRESHOLD = 0.90


# ---------- features ----------

def test_feature_shape_and_finite():
    for cat in CATEGORY_NAMES:
        feats = extract_features(render_sample(cat, 123))
        assert feats.shape == (FEATURE_DIM,)
        assert np.all(np.isfinite(feats))


def test_feature_vectors_differ_by_category():
    wet = extract_features(render_sample("wet", 5))
    haz = extract_features(render_sample("hazardous", 5))
    assert not np.allclose(wet, haz)


def test_load_image_rejects_garbage():
    with pytest.raises(InvalidImageError):
        load_image(b"this is not an image at all")


# ---------- categories / guidance ----------

def test_every_category_has_guidance():
    for cat in CATEGORY_NAMES:
        g = guidance_for(cat)
        assert g["action"] and g["instruction"] and g["stream"]


def test_low_confidence_flag_logic():
    assert is_low_confidence(0.49) is True
    assert is_low_confidence(0.5) is False
    assert is_low_confidence(0.99) is False


# ---------- dataset + training ----------

def test_dataset_generator_split_counts(tmp_path):
    counts = generate_dataset(str(tmp_path), n_train=4, n_test=3, seed=1)
    assert counts["train/wet"] == 4 and counts["test/hazardous"] == 3
    assert len(os.listdir(tmp_path / "train" / "dry")) == 4


def test_training_accuracy_meets_threshold(trained_model_dir):
    acc = trained_model_dir["metrics"]["accuracy"]
    assert acc >= ACCURACY_THRESHOLD, f"held-out accuracy {acc} < {ACCURACY_THRESHOLD}"


def test_predictor_returns_valid_category(trained_model_dir):
    p = Predictor(trained_model_dir["model_dir"])
    for cat in CATEGORY_NAMES:
        out = p.predict(render_sample(cat, 31337))
        assert out["category"] in CATEGORY_NAMES
        assert 0.0 <= out["confidence"] <= 1.0
        assert out["guidance"]["action"]
        assert out["low_confidence"] == (out["confidence"] < 0.5)


# ---------- ledger / score math ----------

def test_score_empty_society(tmp_path):
    led = ScoreLedger(str(tmp_path / "p.json"))
    s = led.score("greenview")
    assert s["total_pickups"] == 0
    assert s["segregation_score_pct"] is None


def test_score_mixed_correct_incorrect(tmp_path):
    led = ScoreLedger(str(tmp_path / "p.json"))
    led.record_pickup("greenview", "wet", True)
    led.record_pickup("greenview", "wet", True)
    led.record_pickup("greenview", "dry", True)
    led.record_pickup("greenview", "hazardous", False)
    led.record_pickup("other-society", "wet", False)
    s = led.score("greenview")
    assert s["total_pickups"] == 4 and s["correct"] == 3
    assert s["segregation_score_pct"] == 75.0
    assert s["by_category"]["wet"] == {"total": 2, "correct": 2}


def test_ledger_persistence_across_instances(tmp_path):
    path = str(tmp_path / "p.json")
    ScoreLedger(path).record_pickup("a", "recyclable", True)
    s = ScoreLedger(path).score("a")
    assert s["total_pickups"] == 1 and s["segregation_score_pct"] == 100.0


def test_ledger_rejects_bad_inputs(tmp_path):
    led = ScoreLedger(str(tmp_path / "p.json"))
    with pytest.raises(ValueError):
        led.record_pickup("", "wet", True)
    with pytest.raises(ValueError):
        led.record_pickup("a", "plastic", True)
    with pytest.raises(ValueError):
        led.record_pickup("a", "wet", "yes")


# ---------- API ----------

def _post_image(client, data: bytes, name="x.png"):
    return client.post("/api/classify", files={"image": (name, data, "image/png")})


def test_api_classify_happy(client):
    r = _post_image(client, png_bytes(render_sample("recyclable", 77)))
    assert r.status_code == 200
    body = r.json()
    assert body["category"] in CATEGORY_NAMES
    assert body["guidance"]["stream"]
    assert "low_confidence" in body


def test_api_classify_empty_400(client):
    r = _post_image(client, b"")
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "empty_image"


def test_api_classify_corrupt_422(client):
    r = _post_image(client, b"\x89PNG not really a png just text")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_image"


def test_api_classify_oversize_413(client, monkeypatch):
    import wastevision.app as app_module
    monkeypatch.setattr(app_module, "MAX_IMAGE_BYTES", 100)
    big = png_bytes(Image.new("RGB", (400, 400), (200, 30, 30)))
    assert len(big) > 100
    r = _post_image(client, big)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "image_too_large"


def test_api_pickups_and_score(client):
    r = client.post("/api/pickups", json={"society_id": "lakeview",
                                          "category": "wet",
                                          "collector_confirmed_correct": True})
    assert r.status_code == 200 and r.json()["ok"] is True
    client.post("/api/pickups", json={"society_id": "lakeview",
                                      "category": "dry",
                                      "collector_confirmed_correct": False})
    s = client.get("/api/score/lakeview")
    assert s.status_code == 200
    assert s.json()["segregation_score_pct"] == 50.0


def test_api_score_unknown_society(client):
    s = client.get("/api/score/never-seen")
    assert s.status_code == 200
    assert s.json()["total_pickups"] == 0
    assert s.json()["segregation_score_pct"] is None


def test_api_pickup_invalid_category_422(client):
    r = client.post("/api/pickups", json={"society_id": "x", "category": "plastic",
                                          "collector_confirmed_correct": True})
    assert r.status_code == 422


def test_api_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True


# ---------- CNN predictor (primary backend) ----------

@pytest.fixture(scope="session")
def cnn_model_dir(tmp_path_factory):
    """Train a tiny real CNN into a tmp model dir (cnn.pt + meta.json)."""
    import json

    from wastevision.cnn import save_checkpoint, train_cnn

    root = tmp_path_factory.mktemp("wvcnn")
    model_dir = root / "model"
    model_dir.mkdir()

    def build(n, base):
        X, y = [], []
        for ci, cat in enumerate(CATEGORY_NAMES):
            for i in range(n):
                X.append(render_sample(cat, base + ci * 10_000 + i))
                y.append(ci)
        return X, y

    Xtr, ytr = build(12, 555_000)
    Xte, yte = build(6, 777_000)
    metrics = train_cnn(Xtr, ytr, Xte, yte, epochs=4, batch_size=32, seed=3)
    save_checkpoint(metrics["model"], str(model_dir / "cnn.pt"))
    (model_dir / "meta.json").write_text(json.dumps(
        {"model_kind": "cnn-pytorch", "classes": CATEGORY_NAMES,
         "held_out_accuracy": metrics["accuracy"], "input_size": 64}))
    return str(model_dir)


def test_cnn_predictor_loads_and_predicts(cnn_model_dir):
    p = Predictor(cnn_model_dir)
    assert p.backend == "cnn"
    assert p.kind == "cnn-pytorch"
    for cat in CATEGORY_NAMES:
        out = p.predict(render_sample(cat, 4242))
        assert out["category"] in CATEGORY_NAMES
        assert out["model_kind"] == "cnn-pytorch"
        assert 0.0 <= out["confidence"] <= 1.0
        total = sum(out["probabilities"].values())
        assert abs(total - 1.0) < 0.01, f"probabilities sum to {total}"
        assert out["confidence"] == max(out["probabilities"].values())
        assert out["guidance"]["action"]


def test_cnn_predictor_prefers_cnn_over_rf_bundle(cnn_model_dir, trained_model_dir):
    # A model dir containing BOTH bundles must serve the CNN (meta-driven).
    import shutil
    for name in ("model.pkl",):
        shutil.copy(os.path.join(trained_model_dir["model_dir"], name),
                    os.path.join(cnn_model_dir, name))
    p = Predictor(cnn_model_dir)
    assert p.backend == "cnn"


# ---------- tiny-LLM identifier layer ----------

def _fake_result():
    return {"category": "wet", "confidence": 0.93,
            "probabilities": {"wet": 0.93, "dry": 0.04,
                              "recyclable": 0.02, "hazardous": 0.01},
            "guidance": guidance_for("wet")}


def test_identifier_fallback_when_llm_unreachable(monkeypatch):
    from wastevision.identifier import identify
    monkeypatch.setenv("LLM_IDENTIFY_ENABLED", "1")
    monkeypatch.setenv("LLM_API_URL", "http://127.0.0.1:9/v1")  # nothing there
    text, used = identify(_fake_result(), timeout=5)
    assert used is False
    assert "wet waste" in text.lower()
    assert "93%" in text


def test_identifier_disabled_uses_template(monkeypatch):
    from wastevision.identifier import identify
    monkeypatch.setenv("LLM_IDENTIFY_ENABLED", "0")
    text, used = identify(_fake_result(), timeout=5)
    assert used is False
    assert "compost" in text.lower()


def test_api_classify_includes_llm_fields(client, monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://127.0.0.1:9/v1")
    r = _post_image(client, png_bytes(render_sample("dry", 99)))
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["llm_identification"], str)
    assert body["llm_identification"]
    assert body["llm_used"] is False
