"""Vector store interface shared by the in-process index and managed backends (ADR 0004)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class VectorHit:
    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


class VectorStore(Protocol):
    def upsert(
        self, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]
    ) -> None: ...

    def search(
        self, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None
    ) -> list[VectorHit]: ...
