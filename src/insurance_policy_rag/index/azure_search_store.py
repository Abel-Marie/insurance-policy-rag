"""Azure AI Search vector store adapter (``azure`` extra). Thin: an existing index with fields
``id`` (key), ``chunk_id``, ``doc_id`` (filterable) and ``embedding`` (vector). Index creation is
left to infrastructure (``infra/azure``)."""

from __future__ import annotations

import base64
import os
from typing import Any

import numpy as np

from insurance_policy_rag.index.base import VectorHit


def doc_key(chunk_id: str) -> str:
    """Azure Search keys allow only letters, digits, '_', '-', '='."""
    return base64.urlsafe_b64encode(chunk_id.encode()).decode()


class AzureSearchStore:
    def __init__(self, client: Any = None, vector_field: str = "embedding") -> None:
        if client is None:
            from azure.core.credentials import AzureKeyCredential
            from azure.search.documents import SearchClient

            client = SearchClient(
                endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
                index_name=os.environ.get("AZURE_SEARCH_INDEX", "policy-chunks"),
                credential=AzureKeyCredential(os.environ["AZURE_SEARCH_API_KEY"]),
            )
        self.client = client
        self.vector_field = vector_field

    def upsert(self, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        docs = [
            {
                "id": doc_key(cid),
                "chunk_id": cid,
                "doc_id": p.get("doc_id", ""),
                self.vector_field: [float(x) for x in vec],
            }
            for cid, vec, p in zip(ids, vectors, payloads, strict=True)
        ]
        self.client.merge_or_upload_documents(documents=docs)

    def _vector_query(self, vector: list[float], k: int) -> Any:
        try:
            from azure.search.documents.models import VectorizedQuery
        except ImportError:  # extra not installed (tests use a fake client)
            return {"kind": "vector", "vector": vector, "k": k, "fields": self.vector_field}
        return VectorizedQuery(vector=vector, k_nearest_neighbors=k, fields=self.vector_field)

    def search(
        self, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None
    ) -> list[VectorHit]:
        flt = None
        if doc_ids is not None:
            flt = " or ".join(f"doc_id eq '{d}'" for d in doc_ids)
        results = self.client.search(
            search_text=None,
            vector_queries=[self._vector_query([float(x) for x in np.ravel(vector)], top_k)],
            filter=flt,
            top=top_k,
            select=["chunk_id", "doc_id"],
        )
        return [
            VectorHit(r["chunk_id"], float(r["@search.score"]), {"doc_id": r["doc_id"]})
            for r in results
        ]
