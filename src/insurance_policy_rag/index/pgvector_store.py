"""PostgreSQL + pgvector store adapter (``pgvector`` extra; RDS in ``infra/aws``).

Thin: one table, cosine distance (``<=>``), parameterised SQL only.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from insurance_policy_rag.index.base import VectorHit

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS {table} (
    chunk_id  text PRIMARY KEY,
    doc_id    text NOT NULL,
    embedding vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS {table}_embedding_hnsw
    ON {table} USING hnsw (embedding vector_cosine_ops);
"""


def to_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in np.ravel(vec)) + "]"


class PgVectorStore:
    def __init__(self, conn: Any = None, table: str = "policy_chunks", dim: int = 256) -> None:
        if not table.isidentifier():
            raise ValueError("table must be a plain identifier")
        if conn is None:
            import psycopg

            conn = psycopg.connect(os.environ["PGVECTOR_DSN"])
        self.conn = conn
        self.table = table
        self.dim = dim

    def create_schema(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(DDL.format(table=self.table, dim=self.dim))
        self.conn.commit()

    def upsert(self, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        sql = (
            f"INSERT INTO {self.table} (chunk_id, doc_id, embedding) VALUES (%s, %s, %s::vector) "
            "ON CONFLICT (chunk_id) DO UPDATE SET doc_id = EXCLUDED.doc_id, "
            "embedding = EXCLUDED.embedding"
        )
        rows = [
            (cid, p.get("doc_id", ""), to_literal(vec))
            for cid, vec, p in zip(ids, vectors, payloads, strict=True)
        ]
        with self.conn.cursor() as cur:
            cur.executemany(sql, rows)
        self.conn.commit()

    def search(
        self, vector: np.ndarray, top_k: int, doc_ids: list[str] | None = None
    ) -> list[VectorHit]:
        where = ""
        params: list[Any] = [to_literal(vector)]
        if doc_ids is not None:
            where = "WHERE doc_id = ANY(%s)"
            params.append(list(doc_ids))
        sql = (
            f"SELECT chunk_id, doc_id, 1 - (embedding <=> %s::vector) AS score FROM {self.table} "
            f"{where} ORDER BY score DESC LIMIT %s"
        )
        # The query vector appears once; parameters follow placeholder order.
        with self.conn.cursor() as cur:
            cur.execute(sql, [*params, top_k])
            rows = cur.fetchall()
        return [VectorHit(r[0], float(r[2]), {"doc_id": r[1]}) for r in rows]
