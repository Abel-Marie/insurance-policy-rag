"""Retrieval ablations: first-stage retrievers, reranking, query rewriting, chunking strategy.

A retrieved chunk *hits* a gold fact when it comes from the gold document, covers an anchor page,
and contains the fact's evidence: the fact value for paragraph anchors, or the complete table row
(``| 3 | 6% |``) for table anchors. This definition works for both chunkers, so naive windows and
section-aware children are scored identically. For table facts we also report whether the row
arrives together with its header line — without it, "6%" is just a number.
"""

from __future__ import annotations

import statistics
from typing import Any

from insurance_policy_rag.evals.graders import ANSWERABLE
from insurance_policy_rag.models import Chunk
from insurance_policy_rag.retrieve.hybrid import HybridRetriever

RETRIEVAL_CONFIGS: dict[str, dict[str, Any]] = {
    "bm25": {"mode": "bm25", "rerank": False, "rewrite": True},
    "dense": {"mode": "dense", "rerank": False, "rewrite": True},
    "hybrid_rrf": {"mode": "hybrid", "rerank": False, "rewrite": True},
    "hybrid_rrf_rerank": {"mode": "hybrid", "rerank": True, "rewrite": True},
    "hybrid_rrf_rerank_no_rewrite": {"mode": "hybrid", "rerank": True, "rewrite": False},
}


def _row_line(evidence: str) -> str:
    cells = [c.split(": ", 1)[1] for c in evidence.split(" — ", 1)[1].split("; ")]
    return "| " + " | ".join(cells) + " |"


def _header_line(evidence: str) -> str:
    cells = [c.split(": ", 1)[0] for c in evidence.split(" — ", 1)[1].split("; ")]
    return "| " + " | ".join(cells) + " |"


def fact_hit(chunk: Chunk, doc_id: str, fact: dict[str, Any]) -> tuple[bool, bool, bool]:
    """(evidence hit, section hit, table row arrives with its header)."""
    if chunk.doc_id != doc_id:
        return False, False, False
    hit = section = with_header = False
    for a in fact["anchors"]:
        if chunk.section_path and chunk.section_path == a["section_path"]:
            section = True
        if a["page"] not in chunk.pages:
            continue
        if a["kind"] == "table_row":
            row = _row_line(a["evidence"])
            lines = {ln.strip() for ln in chunk.text.splitlines()}
            if row in lines:
                hit = True
                with_header = with_header or _header_line(a["evidence"]) in lines
        elif fact["value"] in chunk.text:
            hit = True
    return hit, section, with_header


def evaluate_retrieval(
    retriever: HybridRetriever,
    questions: list[dict[str, Any]],
    truth: dict[str, Any],
    mode: str = "hybrid",
    rerank: bool = True,
    rewrite: bool = True,
    k: int = 8,
    categories: tuple[str, ...] = ANSWERABLE,
) -> dict[str, Any]:
    fact_recall, all_facts, rr, section_recall, header_rate = [], [], [], [], []
    for q in questions:
        if q["category"] not in categories:
            continue
        res = retriever.retrieve(q["question"], mode=mode, rerank=rerank, rewrite=rewrite, top_k=k)
        chunks = [c.chunk for c in res.merged[:k]]
        hits, sections = [], []
        first_rank = None
        for g in q["gold"]:
            fact = truth[g["doc_id"]]["facts"][g["fact"]]
            per = [fact_hit(c, g["doc_id"], fact) for c in chunks]
            hits.append(any(h for h, _, _ in per))
            sections.append(any(s for _, s, _ in per))
            if any(a["kind"] == "table_row" for a in fact["anchors"]):
                header_rate.append(any(h and w for h, _, w in per))
            for rank, (h, _, _) in enumerate(per, start=1):
                if h and (first_rank is None or rank < first_rank):
                    first_rank = rank
        fact_recall.append(sum(hits) / len(hits))
        all_facts.append(all(hits))
        section_recall.append(sum(sections) / len(sections))
        rr.append(1.0 / first_rank if first_rank else 0.0)

    def mean(xs: list[float] | list[bool]) -> float | None:
        return round(statistics.fmean(xs), 4) if xs else None

    return {
        "n_questions": len(fact_recall),
        f"fact_recall@{k}": mean(fact_recall),
        f"all_facts@{k}": mean(all_facts),
        f"mrr@{k}": mean(rr),
        f"section_recall@{k}": mean(section_recall),
        f"table_row_with_header@{k}": mean(header_rate),
        "n_table_facts": len(header_rate),
    }
