#!/usr/bin/env python3
"""Big independent evaluation: EVERY image the v2 model never trained on.

Rebuilds the v2 split (seed 11): per class, the held-out test slice plus
all pool images beyond the train cap were never used in training. Those
form the big test set. Optionally also evaluates a fresh directory of
online images laid out as <root>/<category>/*.jpg (arg 1).
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image

from wastevision.categories import CATEGORY_NAMES
from wastevision.classifier import Predictor
import train_v2 as v2

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_set(p, items, label):
    conf = {c: {d: 0 for d in CATEGORY_NAMES} for c in CATEGORY_NAMES}
    correct = 0
    t0 = time.time()
    for i, (path, cat) in enumerate(items):
        try:
            out = p.predict(Image.open(path))
        except Exception:
            continue
        conf[cat][out["category"]] += 1
        correct += int(out["category"] == cat)
        if (i + 1) % 500 == 0:
            print(f"[{label}] {i+1}/{len(items)} acc so far "
                  f"{correct/(i+1):.4f} ({time.time()-t0:.0f}s)", flush=True)
    n = sum(sum(r.values()) for r in conf.values())
    print(f"== {label}: {correct}/{n} = {correct/max(1,n):.4f} "
          f"in {time.time()-t0:.0f}s")
    for cat in CATEGORY_NAMES:
        row = conf[cat]
        tot = sum(row.values())
        print(f"  {cat}: {row[cat]}/{tot} = {row[cat]/max(1,tot):.4f}  "
              f"errors -> " + ", ".join(f"{d}:{v}" for d, v in row.items()
                                        if d != cat and v))
    return correct, n


def main():
    p = Predictor(os.path.join(BASE, "model"))
    print("backend:", p.backend, p.kind)
    items = []
    for cat in CATEGORY_NAMES:
        files = v2.collect(cat)
        rng = random.Random(11)
        rng.shuffle(files)
        n_test = min(300, int(len(files) * 0.2))
        cap = 2200
        never_trained = files[:n_test] + files[n_test + cap:]
        # wet/hazardous used ALL non-test files in training (788/756 < cap),
        # so for them only the test slice is truly unseen:
        used_rest = min(cap, len(files) - n_test)
        never_trained = files[:n_test] + files[n_test + used_rest:]
        items += [(f, cat) for f in never_trained]
        print(f"{cat}: never-trained {len(never_trained)}")
    random.Random(5).shuffle(items)
    run_set(p, items, "BIG never-trained set")

    if len(sys.argv) > 1:
        root = sys.argv[1]
        fresh = []
        for cat in CATEGORY_NAMES:
            d = os.path.join(root, cat)
            if os.path.isdir(d):
                fresh += [(os.path.join(d, f), cat)
                          for f in sorted(os.listdir(d))
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"fresh online images: {len(fresh)}")
        run_set(p, fresh, "FRESH online set")


if __name__ == "__main__":
    main()
