"""Procedurally generated SYNTHETIC demo dataset.

Each category is rendered with known, deliberately distinct visual traits.
This data exists to prove the training/serving pipeline end to end — it is
NOT real waste photography and the README says so plainly.

Traits per category:
  wet        — green/brown organic blobs, soft edges, dark moist patches
  dry        — beige/tan flat rectangles, straight edges, low saturation
  recyclable — bright saturated plastic colours, shiny white highlights,
               crisp geometric shapes
  hazardous  — near-black base, red/orange warning accents, sharp high
               contrast shapes (warning diamonds / crosses)
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw

from .categories import CATEGORY_NAMES

SIZE = 96


def _noise(draw_img: Image.Image, rng: np.random.Generator, amount: int = 6) -> Image.Image:
    arr = np.asarray(draw_img).astype(np.int16)
    noise = rng.integers(-amount, amount + 1, size=arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def _wet(rng: np.random.Generator) -> Image.Image:
    base = tuple(int(x) for x in rng.integers([70, 80, 30], [110, 120, 60]))
    img = Image.new("RGB", (SIZE, SIZE), base)
    d = ImageDraw.Draw(img)
    for _ in range(rng.integers(6, 11)):  # soft organic blobs
        x, y = rng.integers(0, SIZE - 20), rng.integers(0, SIZE - 20)
        w, h = rng.integers(14, 38), rng.integers(12, 30)
        col = (int(rng.integers(40, 110)), int(rng.integers(90, 160)),
               int(rng.integers(20, 70)))
        d.ellipse([x, y, x + w, y + h], fill=col)
    for _ in range(rng.integers(3, 7)):  # dark moist patches
        x, y = rng.integers(0, SIZE - 14), rng.integers(0, SIZE - 14)
        w = rng.integers(8, 20)
        d.ellipse([x, y, x + w, y + w], fill=(35, 45, 25))
    return _noise(img, rng, 8)


def _dry(rng: np.random.Generator) -> Image.Image:
    base = tuple(int(x) for x in rng.integers([185, 165, 130], [215, 195, 165]))
    img = Image.new("RGB", (SIZE, SIZE), base)
    d = ImageDraw.Draw(img)
    for _ in range(rng.integers(3, 7)):  # flat sheets / boxes, straight edges
        x, y = rng.integers(0, SIZE - 34), rng.integers(0, SIZE - 34)
        w, h = rng.integers(20, 42), rng.integers(16, 36)
        shade = int(rng.integers(160, 225))
        col = (shade, int(shade * rng.uniform(0.85, 0.95)), int(shade * rng.uniform(0.62, 0.8)))
        d.rectangle([x, y, x + w, y + h], fill=col, outline=(120, 105, 80), width=1)
    return _noise(img, rng, 4)


_PLASTIC = [(30, 90, 220), (220, 40, 40), (245, 200, 25), (30, 170, 80),
            (240, 120, 20), (150, 60, 200)]


def _recyclable(rng: np.random.Generator) -> Image.Image:
    img = Image.new("RGB", (SIZE, SIZE), (205, 208, 210))
    d = ImageDraw.Draw(img)
    for _ in range(rng.integers(3, 6)):  # crisp saturated shapes
        col = _PLASTIC[int(rng.integers(0, len(_PLASTIC)))]
        x, y = rng.integers(0, SIZE - 30), rng.integers(0, SIZE - 30)
        w, h = rng.integers(16, 34), rng.integers(20, 40)
        if rng.random() < 0.5:
            d.rectangle([x, y, x + w, y + h], fill=col)
        else:
            d.ellipse([x, y, x + w, y + h], fill=col)
        # shiny highlight streak
        d.rectangle([x + 3, y + 3, x + 6, y + h - 6], fill=(245, 245, 245))
    return _noise(img, rng, 4)


def _hazardous(rng: np.random.Generator) -> Image.Image:
    img = Image.new("RGB", (SIZE, SIZE), (28, 28, 32))
    d = ImageDraw.Draw(img)
    warn = (235, 45, 30) if rng.random() < 0.6 else (245, 130, 20)
    for _ in range(rng.integers(2, 4)):  # warning diamonds
        cx, cy = int(rng.integers(18, SIZE - 18)), int(rng.integers(18, SIZE - 18))
        r = int(rng.integers(10, 18))
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=warn)
        d.rectangle([cx - 2, cy - r // 2, cx + 2, cy + r // 3], fill=(15, 15, 15))
    # battery-like cylinder with warning band
    x, y = int(rng.integers(5, 50)), int(rng.integers(50, 70))
    d.rectangle([x, y, x + 34, y + 14], fill=(70, 70, 80))
    d.rectangle([x, y + 5, x + 34, y + 9], fill=warn)
    return _noise(img, rng, 5)


_RENDERERS = {"wet": _wet, "dry": _dry, "recyclable": _recyclable, "hazardous": _hazardous}


def render_sample(category: str, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return _RENDERERS[category](rng)


def generate_dataset(root: str, n_train: int = 48, n_test: int = 16,
                     seed: int = 42) -> dict:
    """Write train/test PNGs under root/{train,test}/{category}/ and return counts."""
    counts = {}
    for split, n, offset in (("train", n_train, 0), ("test", n_test, 100_000)):
        for ci, cat in enumerate(CATEGORY_NAMES):
            out = os.path.join(root, split, cat)
            os.makedirs(out, exist_ok=True)
            for i in range(n):
                img = render_sample(cat, seed + offset + ci * 10_000 + i)
                img.save(os.path.join(out, f"{cat}_{i:03d}.png"))
            counts[f"{split}/{cat}"] = n
    return counts
