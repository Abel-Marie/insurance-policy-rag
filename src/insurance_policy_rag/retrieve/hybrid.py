"""Hybrid retrieval: BM25 + dense embeddings fused with Reciprocal Rank Fusion, then reranked.

Modes (used by the ablation): ``bm25``, ``dense``, ``hybrid`` (RRF), each optionally followed by
the reranker. Retrieval runs once per sub-query from :mod:`query_rewrite`; per-sub-query results
are interleaved so every part of a comparison or conjunction is represented in the final top-k.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from insurance_policy_rag.config import Settings, get_settings
from insurance_policy_rag.index.base import VectorStore
from insurance_policy_rag.index.factory import make_store
from insurance_policy_rag.index.local_store import LocalVectorStore
from insurance_policy_rag.ingest.chunker import chunk_corpus
from insurance_policy_rag.ingest.loader import load_parsed_corpus
from insurance_policy_rag.models import Chunk, Parent, ScoredChunk
from insurance_policy_rag.retrieve.bm25 import BM25
from insurance_policy_rag.retrieve.embeddings import Embedder, LsaEmbedder
from insurance_policy_rag.retrieve.entities import EntityLexicon
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis, SubQuery, analyze
from insurance_policy_rag.retrieve.rerank import FeatureReranker, Reranker
from insurance_policy_rag.text import content_terms


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d)), ranks starting at 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


@dataclass
class RetrievalResult:
    analysis: QueryAnalysis
    per_subquery: list[list[ScoredChunk]]
    merged: list[ScoredChunk]
    parents: list[Parent] = field(default_factory=list)


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        parents: dict[str, Parent],
        lexicon: EntityLexicon,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
        candidate_k: int = 50,
        top_k: int = 8,
    ) -> None:
        self.chunks = chunks
        self.parents = parents
        self.lexicon = lexicon
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.bm25 = BM25([content_terms(c.index_text) for c in chunks])
        self.embedder = embedder or LsaEmbedder()
        self.embedder.fit([c.index_text for c in chunks])
        vectors = self.embedder.encode([c.index_text for c in chunks])
        self.store: VectorStore = store or LocalVectorStore()
        self.store.upsert(
            [c.chunk_id for c in chunks],
            vectors,
            [{"doc_id": c.doc_id, "idx": i} for i, c in enumerate(chunks)],
        )
        self._idx = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.reranker: Reranker = reranker or FeatureReranker(lexicon)

    # -- first-stage retrievers ---------------------------------------------------------------
    def bm25_search(self, text: str, k: int) -> list[tuple[int, float]]:
        return self.bm25.top_k(content_terms(text), k)

    def dense_search(self, text: str, k: int) -> list[tuple[int, float]]:
        q = self.embedder.encode([text])[0]
        return [(self._idx[h.id], h.score) for h in self.store.search(q, k)]

    def candidates(self, text: str, mode: str = "hybrid") -> list[ScoredChunk]:
        k = self.candidate_k
        bm = self.bm25_search(text, k) if mode in ("bm25", "hybrid") else []
        de = self.dense_search(text, k) if mode in ("dense", "hybrid") else []
        bm_d, de_d = dict(bm), dict(de)
        if mode == "bm25":
            order = [(i, s) for i, s in bm]
        elif mode == "dense":
            order = [(i, s) for i, s in de]
        else:
            fused = rrf_fuse([[i for i, _ in bm], [i for i, _ in de]], self.rrf_k)
            order = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        fused_all = rrf_fuse([[i for i, _ in bm], [i for i, _ in de]], self.rrf_k)
        out = []
        for rank, (i, score) in enumerate(order):
            feats = {
                "bm25": bm_d.get(i, 0.0),
                "dense": de_d.get(i, 0.0),
                "rrf": fused_all.get(i, 0.0),
            }
            out.append(ScoredChunk(self.chunks[i], score, rank, feats))
        return out

    # -- full retrieval -----------------------------------------------------------------------
    def retrieve_sub(
        self, sub: SubQuery, mode: str = "hybrid", rerank: bool = True, rewrite: bool = True
    ) -> list[ScoredChunk]:
        text = sub.retrieval_text if rewrite else sub.text
        cands = self.candidates(text, mode)
        return self.reranker.rerank(sub, cands) if rerank else cands

    def retrieve(
        self,
        question: str | QueryAnalysis,
        mode: str = "hybrid",
        rerank: bool = True,
        rewrite: bool = True,
        top_k: int | None = None,
    ) -> RetrievalResult:
        analysis = (
            question if isinstance(question, QueryAnalysis) else analyze(question, self.lexicon)
        )
        top_k = top_k or self.top_k
        subs = analysis.subqueries
        if not rewrite:
            subs = [
                SubQuery(
                    analysis.question,
                    analysis.question,
                    [t for s in subs for t in s.terms],
                    analysis.subject,
                    subs[0].slots if subs else {},
                )
            ]
        per_sub = [self.retrieve_sub(s, mode, rerank, rewrite) for s in subs]
        merged = interleave(per_sub, top_k)
        return RetrievalResult(analysis, per_sub, merged, self.parents_of(merged))

    def parents_of(self, chunks: list[ScoredChunk]) -> list[Parent]:
        seen: dict[str, Parent] = {}
        for c in chunks:
            seen.setdefault(c.chunk.parent_id, self.parents[c.chunk.parent_id])
        return list(seen.values())


def interleave(rankings: list[list[ScoredChunk]], top_k: int) -> list[ScoredChunk]:
    out: list[ScoredChunk] = []
    seen: set[str] = set()
    depth = 0
    while len(out) < top_k and any(depth < len(r) for r in rankings):
        for r in rankings:
            if depth < len(r) and r[depth].chunk.chunk_id not in seen:
                seen.add(r[depth].chunk.chunk_id)
                out.append(r[depth])
                if len(out) == top_k:
                    break
        depth += 1
    return out


def build_retriever(
    settings: Settings | None = None,
    strategy: str | None = None,
    docs_and_manifest: tuple[list[Any], list[dict[str, Any]]] | None = None,
) -> HybridRetriever:
    settings = settings or get_settings()
    strategy = strategy or settings.chunker
    docs, manifest = docs_and_manifest or load_parsed_corpus(settings)
    chunks, parents = chunk_corpus(
        docs,
        strategy,
        target_words=settings.child_target_words,
        window_words=settings.naive_chunk_words,
        overlap_words=settings.naive_overlap_words,
    )
    return HybridRetriever(
        chunks,
        parents,
        EntityLexicon(manifest),
        embedder=LsaEmbedder(dim=settings.embedding_dim),
        store=make_store(settings),
        rrf_k=settings.rrf_k,
        candidate_k=settings.retrieve_top_k,
        top_k=settings.rerank_top_k,
    )
