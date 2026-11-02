"""Rerankers.

:class:`FeatureReranker` is the offline substitute for a cross-encoder: a fixed linear model over
query-chunk features — fused retrieval rank, normalised BM25 and dense scores, entity agreement
between the question subject and the chunk's document, attribute-term coverage, section-title
match, and whether a table in the chunk has a row matching the question's year/age slot. It reads
the (query, chunk) pair jointly like a cross-encoder does, but it is hand-specified, not learned.

:class:`CrossEncoderReranker` wraps a ``sentence-transformers`` CrossEncoder (``neural`` extra).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from insurance_policy_rag.ingest.parser import parse_markdown_table
from insurance_policy_rag.models import ScoredChunk
from insurance_policy_rag.retrieve.entities import EntityLexicon
from insurance_policy_rag.retrieve.query_rewrite import SubQuery, term_group
from insurance_policy_rag.text import content_terms, label_matches


class Reranker(Protocol):
    def rerank(self, sub: SubQuery, candidates: list[ScoredChunk]) -> list[ScoredChunk]: ...


def table_slot_match(text: str, slots: dict[str, int]) -> float:
    """1.0 if a table row label in ``text`` matches a year/age slot, else 0."""
    if not slots or "|" not in text:
        return 0.0
    _, rows = parse_markdown_table(text)
    for row in rows:
        if not row:
            continue
        for value in slots.values():
            if label_matches(row[0], value):
                return 1.0
    return 0.0


def term_coverage(terms: list[str], stems: set[str]) -> float:
    if not terms:
        return 0.0
    return sum(1 for t in terms if term_group(t) & stems) / len(terms)


def entity_agreement(sub: SubQuery, doc_id: str, lexicon: EntityLexicon) -> float:
    """+1 when the chunk comes from the question subject's document(s); -1 when the subject is a
    product and the chunk belongs to a different product; -0.5 when the subject is a product and
    the chunk is from a generic document (guide/regulation), or when the subject is a specific
    guide/regulation and the chunk is from another document."""
    if sub.subject is None:
        return 0.0
    ent = sub.subject.entity
    if doc_id in ent.doc_ids:
        return 1.0
    if ent.kind == "insurer":
        return 0.0
    other_product = lexicon.product_of_doc(doc_id)
    if ent.kind == "product":
        return -1.0 if other_product else -0.5
    if ent.kind in ("document", "jurisdiction"):
        return -0.5
    return 0.0


@dataclass
class FeatureWeights:
    rrf: float = 1.0
    bm25: float = 0.6
    dense: float = 0.4
    entity: float = 1.0
    coverage: float = 1.2
    title: float = 0.5
    slot: float = 0.6


class FeatureReranker:
    def __init__(self, lexicon: EntityLexicon, weights: FeatureWeights | None = None) -> None:
        self.lexicon = lexicon
        self.w = weights or FeatureWeights()

    def rerank(self, sub: SubQuery, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        max_bm25 = max(c.features.get("bm25", 0.0) for c in candidates) or 1.0
        max_rrf = max(c.features.get("rrf", 0.0) for c in candidates) or 1.0
        out = []
        for c in candidates:
            stems = set(content_terms(c.chunk.index_text))
            title_stems = set(content_terms(c.chunk.section_path + " " + c.chunk.title))
            f = dict(c.features)
            f["bm25_n"] = f.get("bm25", 0.0) / max_bm25
            f["rrf_n"] = f.get("rrf", 0.0) / max_rrf
            f["entity"] = entity_agreement(sub, c.chunk.doc_id, self.lexicon)
            f["coverage"] = term_coverage(sub.terms, stems)
            f["title"] = term_coverage(sub.terms, title_stems)
            f["slot"] = table_slot_match(c.chunk.text, sub.slots)
            score = (
                self.w.rrf * f["rrf_n"]
                + self.w.bm25 * f["bm25_n"]
                + self.w.dense * max(f.get("dense", 0.0), 0.0)
                + self.w.entity * f["entity"]
                + self.w.coverage * f["coverage"]
                + self.w.title * f["title"]
                + self.w.slot * f["slot"]
            )
            out.append(ScoredChunk(c.chunk, score, features=f))
        out.sort(key=lambda s: -s.score)
        for i, s in enumerate(out):
            s.rank = i
        return out


class CrossEncoderReranker:
    """``sentence-transformers`` CrossEncoder adapter (requires the ``neural`` extra)."""

    def __init__(
        self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", model: Any = None
    ) -> None:
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name)
        self.model = model

    def rerank(self, sub: SubQuery, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(sub.retrieval_text, c.chunk.index_text) for c in candidates])
        out = [
            ScoredChunk(c.chunk, float(s), features={**c.features, "cross_encoder": float(s)})
            for c, s in zip(candidates, scores, strict=True)
        ]
        out.sort(key=lambda s: -s.score)
        for i, s in enumerate(out):
            s.rank = i
        return out
