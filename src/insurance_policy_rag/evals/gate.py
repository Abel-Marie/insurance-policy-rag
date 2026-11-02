"""CI hallucination / faithfulness regression gate driven by ``evals/thresholds.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_thresholds(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def check(summary: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    """Return human-readable violations (empty list = pass)."""
    problems = []
    for key, floor in (thresholds.get("min") or {}).items():
        value = summary.get(key)
        if value is None or value < floor:
            problems.append(f"{key} = {value} < minimum {floor}")
    for key, ceiling in (thresholds.get("max") or {}).items():
        value = summary.get(key)
        if value is None or value > ceiling:
            problems.append(f"{key} = {value} > maximum {ceiling}")
    return problems
