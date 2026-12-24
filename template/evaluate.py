"""Minimal domain evaluation stub for the Meta-Harness template.

To adapt this template to your domain, replace `load_tasks()` and
`evaluate_candidate()` while keeping the return contract:
  {"score": float, "passed": int, "total": int, "traces": list[dict]}
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def load_tasks() -> list[dict[str, Any]]:
    """Return the search/validation tasks. Keep final test data outside this workspace."""
    return [
        {"id": "t1", "text": "Need a copy of my April invoice", "label": "billing"},
        {"id": "t2", "text": "I was charged twice on my card", "label": "billing"},
        {"id": "t3", "text": "My package tracking has not updated", "label": "shipping"},
        {"id": "t4", "text": "The app shows a login error after update", "label": "technical"},
        {"id": "t5", "text": "What are your business hours?", "label": "general"},
    ]


def load_candidate_class(candidate_path: Path) -> type:
    """Dynamically load `Harness` from a candidate Python file."""
    module_name = f"candidate_{candidate_path.stem}_{abs(hash(str(candidate_path)))}"
    spec = importlib.util.spec_from_file_location(module_name, candidate_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {candidate_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise

    harness_cls = getattr(module, "Harness", None)
    if harness_cls is None or not callable(getattr(harness_cls, "predict", None)):
        raise ValueError(f"{candidate_path} must define a `Harness` class with a `predict(task)` method")
    return harness_cls


def validate_candidate(candidate_path: Path) -> tuple[bool, str]:
    """Check that a candidate file imports cleanly and exposes `Harness.predict`."""
    try:
        harness_cls = load_candidate_class(candidate_path)
        harness_cls()
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def evaluate_candidate(candidate_path: Path) -> dict[str, Any]:
    """Evaluate a candidate harness on `load_tasks()` and return score + traces."""
    harness_cls = load_candidate_class(candidate_path)
    harness = harness_cls()
    tasks = load_tasks()

    passed = 0
    traces: list[dict[str, Any]] = []
    for task in tasks:
        task_input = {k: v for k, v in task.items() if k != "label"}
        try:
            prediction = str(harness.predict(task_input))
            error = None
        except Exception as exc:
            prediction = ""
            error = f"{type(exc).__name__}: {exc}"
        correct = error is None and prediction == task["label"]
        if correct:
            passed += 1
        traces.append(
            {
                "task_id": task["id"],
                "input": task["text"],
                "expected": task["label"],
                "predicted": prediction,
                "correct": correct,
                "error": error,
            }
        )

    total = len(tasks)
    score = round(passed / total, 4) if total else 0.0
    return {
        "candidate": candidate_path.name,
        "score": score,
        "passed": passed,
        "total": total,
        "traces": traces,
    }
