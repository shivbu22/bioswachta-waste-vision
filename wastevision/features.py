"""Hand-crafted image features for the baseline classifier.

Feature vector (fixed length, FEATURE_DIM):
  - HSV histograms: hue 12 + saturation 6 + value 6 (normalised)
  - RGB + HSV channel means and stds: 12
  - Edge density: mean gradient magnitude + strong-edge fraction: 2
  - Texture: local-std mean + gradient-energy: 2
  - Fractions: bright-highlight pixels, dark pixels, warning (red/orange)
    pixels, green pixels, blue pixels: 5
Total: 45 features. Deliberately simple and explainable — this is a
baseline, not a deep model.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

IMG_SIZE = 96
FEATURE_DIM = 45


class InvalidImageError(ValueError):
    """Raised when bytes cannot be decoded as an image."""


def load_image(data: bytes) -> Image.Image:
    """Decode bytes to an RGB PIL image, or raise InvalidImageError."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"cannot decode image: {exc}") from exc
    return img.convert("RGB")


def extract_features(img: Image.Image) -> np.ndarray:
    """Extract the fixed-length feature vector from a PIL RGB image."""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    rgb = np.asarray(img).astype(np.float64) / 255.0  # H x W x 3
    hsv_norm = np.asarray(img.convert("HSV")).astype(np.float64)
    hsv_norm[..., 0] /= 255.0
    hsv_norm[..., 1] /= 255.0
    hsv_norm[..., 2] /= 255.0

    h, s, v = hsv_norm[..., 0], hsv_norm[..., 1], hsv_norm[..., 2]

    hue_hist, _ = np.histogram(h, bins=12, range=(0, 1))
    sat_hist, _ = np.histogram(s, bins=6, range=(0, 1))
    val_hist, _ = np.histogram(v, bins=6, range=(0, 1))
    hists = np.concatenate([hue_hist, sat_hist, val_hist]).astype(np.float64)
    hists /= max(hists.sum(), 1.0)

    gray = rgb.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_mean = float((gx.mean() + gy.mean()) / 2.0)
    edge_strong = float(((gx > 0.25).mean() + (gy > 0.25).mean()) / 2.0)
    # texture: mean local std over 8x8 blocks + gradient energy
    blocks = gray.reshape(12, 8, 12, 8)
    local_std = float(blocks.std(axis=(1, 3)).mean())
    grad_energy = float((gx ** 2).mean() + (gy ** 2).mean())

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    bright = float(((v > 0.85) & (s < 0.35)).mean())       # shiny highlights
    dark = float((v < 0.2).mean())
    warning = float((((h < 0.06) | (h > 0.94)) & (s > 0.45) & (v > 0.3)).mean()
                    + ((h >= 0.06) & (h < 0.13) & (s > 0.5) & (v > 0.4)).mean())
    green_frac = float(((h > 0.18) & (h < 0.48) & (s > 0.25)).mean())
    blue_frac = float(((h > 0.52) & (h < 0.72) & (s > 0.3)).mean())

    moments = []
    for arr in (r, g, b, h, s, v):
        moments += [float(arr.mean()), float(arr.std())]

    feats = np.concatenate([
        hists,
        np.array(moments, dtype=np.float64),
        np.array([edge_mean, edge_strong, local_std, grad_energy,
                  bright, dark, warning, green_frac, blue_frac], dtype=np.float64),
    ])
    assert feats.shape == (FEATURE_DIM,), feats.shape
    return feats


def features_from_bytes(data: bytes) -> np.ndarray:
    return extract_features(load_image(data))
