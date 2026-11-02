"""Build the configured vector store (``IPR_INDEX_BACKEND``)."""

from __future__ import annotations

from insurance_policy_rag.config import Settings
from insurance_policy_rag.index.base import VectorStore
from insurance_policy_rag.index.local_store import LocalVectorStore


def make_store(settings: Settings) -> VectorStore:
    backend = settings.index_backend
    if backend == "local":
        return LocalVectorStore()
    if backend == "qdrant":
        from insurance_policy_rag.index.qdrant_store import QdrantStore

        store = QdrantStore(dim=settings.embedding_dim)
        store.ensure_collection()
        return store
    if backend == "azure_search":
        from insurance_policy_rag.index.azure_search_store import AzureSearchStore

        return AzureSearchStore()
    if backend == "pgvector":
        from insurance_policy_rag.index.pgvector_store import PgVectorStore

        pg = PgVectorStore(dim=settings.embedding_dim)
        pg.create_schema()
        return pg
    raise ValueError(f"unknown index backend {backend!r}")
