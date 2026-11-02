"""In-process NumPy vector store (default backend; exact cosine search)."""

from __future__ import annotations

from typing import Any

import numpy as np

from insurance_policy_rag.index.base import VectorHit


class LocalVectorStore:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        self.matrix: np.ndarray | None = None

    def upsert(self, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
        index = {cid: i for i, cid in enumerate(self.ids)}
        new_rows = []
        for cid, vec, payload in zip(ids, vectors, payloads, strict=True):
            if cid in index and self.matrix is not None:
                self.matrix[index[cid]] = vec
                self.payloads[index[cid]] = payload
            else:
                self.ids.append(cid)
                self.payloads.append(payload)
                new_rows.append(vec)
        if new_rows:
            block = np.vstack(new_rows)
            self.matrix = block if self.matrix is None else np.vstack([self.matrix, block])

    def search(
        self, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None
    ) -> list[VectorHit]:
        if self.matrix is None:
            return []
        q = np.asarray(vector, dtype=np.float32).ravel()
        q = q / (np.linalg.norm(q) + 1e-9)
        sims = self.matrix @ q
        if doc_ids is not None:
            allowed = set(doc_ids)
            mask = np.array([p.get("doc_id") in allowed for p in self.payloads])
            sims = np.where(mask, sims, -np.inf)
        order = np.argsort(-sims, kind="stable")[:top_k]
        return [
            VectorHit(self.ids[i], float(sims[i]), self.payloads[i])
            for i in order
            if np.isfinite(sims[i])
        ]
