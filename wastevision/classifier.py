"""Train / save / load / predict for the Waste Vision classifier.

Serving (Predictor) is CNN-first: when model/meta.json says
"cnn-pytorch" and model/cnn.pt loads, the PyTorch CNN
(wastevision/cnn.py) is the primary model and its softmax is the
probability source. Otherwise Predictor falls back to the baseline
bundle below — a scikit-learn RandomForest on hand-crafted features
(numpy nearest-centroid if sklearn is unavailable). train() in this
module still trains that RandomForest baseline; the CNN is trained by
scripts/train_cnn.py, which also rewrites meta.json.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
from PIL import Image

from .categories import CATEGORY_NAMES, guidance_for, is_low_confidence
from .features import extract_features

MODEL_FILE = "model.pkl"
META_FILE = "meta.json"


class _NearestCentroid:
    def __init__(self, mean, std, centroids, classes):
        self.mean, self.std, self.centroids, self.classes_ = mean, std, centroids, classes

    def predict_proba(self, X):
        Xs = (X - self.mean) / self.std
        d = ((Xs[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        logits = -d
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)


def _make_model():
    try:
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1), "sklearn-random-forest"
    except ImportError:
        return None, "numpy-nearest-centroid"


def _fit_fallback(X, y):
    classes = np.array(CATEGORY_NAMES)
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xs = (X - mean) / std
    centroids = np.stack([Xs[y == c].mean(axis=0) for c in classes])
    return _NearestCentroid(mean, std, centroids, classes)


def load_split(data_root: str, split: str):
    X, y = [], []
    for cat in CATEGORY_NAMES:
        folder = os.path.join(data_root, split, cat)
        for name in sorted(os.listdir(folder)):
            if name.endswith(".png"):
                X.append(extract_features(Image.open(os.path.join(folder, name))))
                y.append(cat)
    return np.array(X), np.array(y)


def train(data_root: str, model_dir: str) -> dict:
    """Train on data_root/train, evaluate on data_root/test, save bundle.

    Returns a metrics dict (accuracy + per-class precision/recall/support)."""
    from sklearn.metrics import accuracy_score, classification_report

    Xtr, ytr = load_split(data_root, "train")
    Xte, yte = load_split(data_root, "test")

    model, kind = _make_model()
    if model is None:
        model = _fit_fallback(Xtr, ytr)
    else:
        model.fit(Xtr, ytr)

    proba_classes = list(getattr(model, "classes_", CATEGORY_NAMES))
    proba = model.predict_proba(Xte)
    pred = [proba_classes[i] for i in np.argmax(proba, axis=1)]

    acc = float(accuracy_score(yte, pred))
    report = classification_report(yte, pred, output_dict=True, zero_division=0)

    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, MODEL_FILE), "wb") as f:
        pickle.dump({"model": model, "kind": kind, "classes": CATEGORY_NAMES}, f)
    import json
    with open(os.path.join(model_dir, META_FILE), "w") as f:
        json.dump({"model_kind": kind, "classes": CATEGORY_NAMES,
                   "held_out_accuracy": acc}, f, indent=2)
    return {"accuracy": acc, "report": report, "model_kind": kind,
            "n_train": int(len(ytr)), "n_test": int(len(yte))}


class Predictor:
    """CNN primary (meta.json model_kind == 'cnn-pytorch' + cnn.pt),
    RandomForest pickle bundle as automatic fallback."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._cnn = None
        self.model = None
        meta = {}
        meta_path = os.path.join(model_dir, META_FILE)
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except (ValueError, OSError):
                meta = {}
        self.meta = meta

        if meta.get("model_kind") == "cnn-pytorch":
            try:
                from .cnn import CNNBackend
                self._cnn = CNNBackend(model_dir)
            except Exception:
                self._cnn = None  # fall through to the RF bundle

        if self._cnn is not None:
            self.kind = self._cnn.kind
            self.classes = list(self._cnn.classes)
            self._proba_classes = self.classes
            self.backend = "cnn"
        else:
            with open(os.path.join(model_dir, MODEL_FILE), "rb") as f:
                bundle = pickle.load(f)
            self.model = bundle["model"]
            self.kind = bundle["kind"]
            self.classes = list(bundle["classes"])
            # sklearn models order proba columns by their own classes_
            self._proba_classes = list(getattr(self.model, "classes_", self.classes))
            self.backend = "random-forest"

    def predict(self, img: Image.Image) -> dict:
        if self._cnn is not None:
            proba = self._cnn.predict_proba(img)
        else:
            feats = extract_features(img).reshape(1, -1)
            proba = self.model.predict_proba(feats)[0]
        best = int(np.argmax(proba))
        category = self._proba_classes[best]
        confidence = float(proba[best])
        low = is_low_confidence(confidence)
        return {
            "category": category,
            "confidence": round(confidence, 4),
            "low_confidence": low,
            "needs_collector_confirmation": low,
            "guidance": guidance_for(category),
            "probabilities": {c: round(float(p), 4)
                              for c, p in zip(self._proba_classes, proba)},
            "model_kind": self.kind,
        }
