"""Qdrant vector store adapter (``qdrant`` extra). Thin: one collection, cosine distance.

Qdrant point IDs must be integers or UUIDs, so chunk IDs are mapped to UUIDv5 and kept in the
payload.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import numpy as np

from insurance_policy_rag.index.base import VectorHit

_NS = uuid.UUID("6f1c2a0e-7d7b-4c8e-9a51-2f0b9d4e8c11")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


class QdrantStore:
    def __init__(
        self,
        collection: str = "policy_chunks",
        dim: int = 256,
        client: Any = None,
        models: Any = None,
    ) -> None:
        self.collection = collection
        self.dim = dim
        if client is None:
            from qdrant_client import QdrantClient

            client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"))
        self.client = client
        self._models: Any = models

    def _m(self) -> Any:
        if self._models is None:
            from qdrant_client import models

            self._models = models
        return self._models

    def ensure_collection(self) -> None:
        m = self._m()
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=m.VectorParams(size=self.dim, distance=m.Distance.COSINE),
            )

    def upsert(self, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        m = self._m()
        points = [
            m.PointStruct(
                id=point_id(cid), vector=[float(x) for x in vec], payload={**p, "chunk_id": cid}
            )
            for cid, vec, p in zip(ids, vectors, payloads, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(
        self, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None
    ) -> list[VectorHit]:
        m = self._m()
        flt = None
        if doc_ids is not None:
            flt = m.Filter(
                must=[m.FieldCondition(key="doc_id", match=m.MatchAny(any=list(doc_ids)))]
            )
        res = self.client.query_points(
            collection_name=self.collection,
            query=[float(x) for x in np.asarray(vector).ravel()],
            limit=top_k,
            query_filter=flt,
            with_payload=True,
        )
        return [
            VectorHit(p.payload["chunk_id"], float(p.score), dict(p.payload)) for p in res.points
        ]
