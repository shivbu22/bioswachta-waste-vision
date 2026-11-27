import io
import os
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wastevision.classifier import train as train_model
from wastevision.dataset import generate_dataset


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory):
    """Generate a small synthetic dataset and train a real model from it."""
    root = tmp_path_factory.mktemp("wv")
    data = root / "dataset"
    model = root / "model"
    generate_dataset(str(data), n_train=24, n_test=8, seed=7)
    metrics = train_model(str(data), str(model))
    return {"model_dir": str(model), "data_root": str(data), "metrics": metrics}


@pytest.fixture()
def client(trained_model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", trained_model_dir["model_dir"])
    import wastevision.app as app_module
    monkeypatch.setattr(app_module, "MODEL_DIR", trained_model_dir["model_dir"])
    monkeypatch.setattr(app_module, "_predictor", None)
    from wastevision.ledger import ScoreLedger
    monkeypatch.setattr(app_module, "ledger",
                        ScoreLedger(str(tmp_path / "pickups.json")))
    from fastapi.testclient import TestClient
    return TestClient(app_module.app)


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
