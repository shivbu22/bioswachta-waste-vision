#!/usr/bin/env python3
"""Generate the synthetic demo dataset (train/test) + a few kept samples."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wastevision.categories import CATEGORY_NAMES
from wastevision.dataset import generate_dataset, render_sample

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    counts = generate_dataset(os.path.join(BASE, "data", "dataset"))
    samples = os.path.join(BASE, "data", "samples")
    os.makedirs(samples, exist_ok=True)
    for ci, cat in enumerate(CATEGORY_NAMES):
        for i in range(2):
            render_sample(cat, 9000 + ci * 100 + i).save(
                os.path.join(samples, f"{cat}_{i}.png"))
    print("dataset:", counts)
    print("samples kept in data/samples/")
