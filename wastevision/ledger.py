"""Society segregation-score ledger.

Records collector-verified pickups as JSON and computes each society's
segregation score: the percentage of pickups where the resident's sorting
(checked by the collector) was correct.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone

from .categories import CATEGORIES

_lock = threading.Lock()


def _load(path: str) -> list:
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return []


def _save(path: str, rows: list) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(rows, f, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class ScoreLedger:
    def __init__(self, path: str):
        self.path = path

    def record_pickup(self, society_id: str, category: str,
                      collector_confirmed_correct: bool) -> dict:
        society_id = (society_id or "").strip()
        if not society_id:
            raise ValueError("society_id is required")
        if category not in CATEGORIES:
            raise ValueError(f"unknown category: {category}")
        if not isinstance(collector_confirmed_correct, bool):
            raise ValueError("collector_confirmed_correct must be a boolean")
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "society_id": society_id,
            "category": category,
            "collector_confirmed_correct": collector_confirmed_correct,
        }
        with _lock:
            rows = _load(self.path)
            rows.append(record)
            _save(self.path, rows)
        return record

    def all_pickups(self) -> list:
        with _lock:
            return _load(self.path)

    def score(self, society_id: str) -> dict:
        rows = [r for r in self.all_pickups() if r["society_id"] == society_id]
        total = len(rows)
        correct = sum(1 for r in rows if r["collector_confirmed_correct"])
        by_category: dict[str, dict] = {}
        for r in rows:
            c = by_category.setdefault(r["category"], {"total": 0, "correct": 0})
            c["total"] += 1
            c["correct"] += int(bool(r["collector_confirmed_correct"]))
        return {
            "society_id": society_id,
            "total_pickups": total,
            "correct": correct,
            "incorrect": total - correct,
            # None (not 0) when there is no data yet — a society with no
            # pickups has no score, which is different from scoring zero.
            "segregation_score_pct": round(100.0 * correct / total, 2) if total else None,
            "by_category": by_category,
        }
