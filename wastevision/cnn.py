"""Compact CNN classifier for Waste Vision (PyTorch, CPU-friendly).

Architecture (input 3x64x64):
  conv block 1: Conv 3->32  + BatchNorm + ReLU + MaxPool  -> 32x32
  conv block 2: Conv 32->64 + BatchNorm + ReLU + MaxPool  -> 16x16
  conv block 3: Conv 64->128+ BatchNorm + ReLU + MaxPool  -> 8x8
  AdaptiveAvgPool -> 128-d, Dropout, FC 128->64, ReLU, FC 64->4

~100k parameters. Class order is always categories.CATEGORY_NAMES
(sorted: dry, hazardous, recyclable, wet) — index i of the output is
CATEGORY_NAMES[i], everywhere in this project.

The checkpoint (model/cnn.pt) stores the state_dict plus the class list
and input size so serving never has to guess.
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageEnhance

from .categories import CATEGORY_NAMES

INPUT_SIZE = 64
CNN_FILE = "cnn.pt"
MODEL_KIND = "cnn-pytorch"

_MEAN = (0.5, 0.5, 0.5)
_STD = (0.5, 0.5, 0.5)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_backbone_model(arch: str, num_classes: int = len(CATEGORY_NAMES),
                         pretrained: bool = False):
    """Pretrained-backbone CNN (transfer learning). arch: 'mobilenet_v3'.

    Training passes pretrained=True (ImageNet weights); serving builds
    with pretrained=False and loads the checkpoint state_dict."""
    if arch != "mobilenet_v3":
        raise ValueError(f"unknown arch: {arch}")
    import torch.nn as nn
    from torchvision import models
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v3_small(weights=weights)
    in_features = net.classifier[3].in_features
    net.classifier[3] = nn.Linear(in_features, num_classes)
    return net


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_model(num_classes: int = len(CATEGORY_NAMES)):
    torch, nn = _torch()

    class WasteCNN(nn.Module):
        def __init__(self):
            super().__init__()
            def block(cin, cout):
                return nn.Sequential(
                    nn.Conv2d(cin, cout, 3, padding=1),
                    nn.BatchNorm2d(cout),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
            self.features = nn.Sequential(
                block(3, 32), block(32, 64), block(64, 128),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    return WasteCNN()


def preprocess(img: Image.Image, input_size: int = INPUT_SIZE,
               mean=_MEAN, std=_STD):
    """PIL image -> normalised float tensor (3, S, S)."""
    torch, _ = _torch()
    im = img.convert("RGB").resize((input_size, input_size), Image.BILINEAR)
    arr = np.asarray(im).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    return (t - mean_t) / std_t


def _augment(img: Image.Image, rng: random.Random) -> Image.Image:
    """Light augmentation: flip, small rotation, brightness/contrast jitter."""
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if rng.random() < 0.8:
        img = img.rotate(rng.uniform(-20, 20), resample=Image.BILINEAR,
                         fillcolor=(128, 128, 128))
    if rng.random() < 0.8:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
    return img


class _AugDataset:
    """Minimal torch Dataset over PIL images with on-the-fly augmentation."""

    def __init__(self, images, labels, augment: bool, seed: int,
                 input_size: int = INPUT_SIZE, mean=_MEAN, std=_STD):
        self.images, self.labels, self.augment = images, labels, augment
        self.input_size, self.mean, self.std = input_size, mean, std
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = self.images[i]
        if self.augment:
            img = _augment(img.copy(), self.rng)
        return preprocess(img, self.input_size, self.mean, self.std), \
            int(self.labels[i])


def train_cnn(train_images, train_labels, test_images, test_labels,
              epochs: int = 10, batch_size: int = 64, lr: float = 1e-3,
              seed: int = 42, log=None, model_factory=None,
              input_size: int = INPUT_SIZE, mean=_MEAN, std=_STD) -> dict:
    """Train WasteCNN and evaluate on the held-out split.

    images: lists of PIL Images; labels: integer indices into
    CATEGORY_NAMES. Returns metrics dict (accuracy, sklearn report,
    confusion matrix as nested lists, seconds per epoch)."""
    import time

    import torch
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cpu")

    train_ds = _AugDataset(train_images, train_labels, augment=True,
                           seed=seed, input_size=input_size,
                           mean=mean, std=std)
    test_ds = _AugDataset(test_images, test_labels, augment=False,
                          seed=seed, input_size=input_size,
                          mean=mean, std=std)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size)

    model = (model_factory() if model_factory else build_model()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss()

    epoch_seconds = []
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
        sched.step()
        epoch_seconds.append(time.time() - t0)
        if log:
            log(f"epoch {epoch + 1}/{epochs} loss={loss.item():.4f} "
                f"({epoch_seconds[-1]:.1f}s)")

    model.eval()
    preds, truth = [], []
    with torch.no_grad():
        for x, y in test_dl:
            preds.extend(model(x.to(device)).argmax(dim=1).tolist())
            truth.extend(y.tolist())
    pred_names = [CATEGORY_NAMES[i] for i in preds]
    true_names = [CATEGORY_NAMES[i] for i in truth]
    acc = float(accuracy_score(true_names, pred_names))
    report = classification_report(true_names, pred_names,
                                   labels=CATEGORY_NAMES,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(true_names, pred_names, labels=CATEGORY_NAMES).tolist()
    return {"model": model, "accuracy": acc, "report": report,
            "confusion": cm, "epoch_seconds": epoch_seconds,
            "n_train": len(train_images), "n_test": len(test_images)}


def save_checkpoint(model, path: str, meta_extra: dict | None = None,
                    arch: str | None = None, input_size: int = INPUT_SIZE,
                    mean=_MEAN, std=_STD):
    import torch
    payload = {"state_dict": model.state_dict(), "classes": CATEGORY_NAMES,
               "input_size": input_size, "model_kind": MODEL_KIND,
               "mean": list(mean), "std": list(std)}
    if arch:
        payload["arch"] = arch
    if meta_extra:
        payload["meta"] = meta_extra
    torch.save(payload, path)


class CNNBackend:
    """Loads model/cnn.pt and serves softmax probabilities."""

    def __init__(self, model_dir: str):
        import base64
        import os

        import torch
        path = os.path.join(model_dir, CNN_FILE)
        if not os.path.exists(path):
            # The repo ships the weights base64-encoded (model/cnn.pt.b64)
            # because the push channel cannot carry binary files; unpack
            # them next to it on first use.
            b64_path = path + ".b64"
            if os.path.exists(b64_path):
                with open(b64_path, "rb") as fh:
                    blob = base64.b64decode(fh.read())
                with open(path, "wb") as fh:
                    fh.write(blob)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.classes = list(payload.get("classes", CATEGORY_NAMES))
        self.input_size = int(payload.get("input_size", INPUT_SIZE))
        self.mean = tuple(payload.get("mean", _MEAN))
        self.std = tuple(payload.get("std", _STD))
        arch = payload.get("arch")
        if arch:
            self.model = build_backbone_model(arch, len(self.classes),
                                              pretrained=False)
        else:
            self.model = build_model(len(self.classes))
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.kind = MODEL_KIND

    def predict_proba(self, img: Image.Image) -> np.ndarray:
        import torch
        x = preprocess(img, self.input_size, self.mean,
                       self.std).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x)
            proba = torch.softmax(logits, dim=1)[0].numpy()
        return np.asarray(proba, dtype=np.float64)
