#!/usr/bin/env python3
"""Train the baseline classifier and write TRAINING_REPORT.md with the
REAL held-out metrics from this run."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wastevision.classifier import train

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    metrics = train(os.path.join(BASE, "data", "dataset"),
                    os.path.join(BASE, "model"))
    rep = metrics["report"]
    lines = [
        "# Training Report — BioSwachta Waste Vision (baseline)",
        "",
        f"- Model: {metrics['model_kind']} on hand-crafted colour/texture features",
        f"- Training images: {metrics['n_train']} (synthetic, procedurally generated)",
        f"- Held-out test images: {metrics['n_test']} (synthetic, separate seeds)",
        f"- **Held-out accuracy: {metrics['accuracy']:.4f} "
        f"({metrics['accuracy'] * 100:.1f}%)**",
        "",
        "## Per-class results (held-out)",
        "",
        "| Category | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for cat in ("wet", "dry", "recyclable", "hazardous"):
        r = rep[cat]
        lines.append(f"| {cat} | {r['precision']:.3f} | {r['recall']:.3f} | "
                     f"{r['f1-score']:.3f} | {int(r['support'])} |")
    lines += [
        "",
        "## Honest scope",
        "",
        "These numbers are measured on SYNTHETIC demo data rendered with known "
        "visual traits per category. They prove the pipeline (features -> train "
        "-> serve -> verify) works end to end. They say nothing about accuracy "
        "on real waste photos — that requires the production path: a CNN "
        "fine-tuned on real pickup photos labelled by collectors.",
        "",
    ]
    with open(os.path.join(BASE, "TRAINING_REPORT.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"accuracy={metrics['accuracy']:.4f} kind={metrics['model_kind']} "
          f"train={metrics['n_train']} test={metrics['n_test']}")
