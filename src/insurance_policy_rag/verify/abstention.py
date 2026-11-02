"""Answer confidence, the abstention gate, and dev-only threshold tuning.

Confidence is provider-agnostic: for each sub-query of the question, the IDF-weighted alignment
between the sub-query's attribute terms and the evidence cited by the *verified* sentences; the
answer's confidence is the minimum over sub-queries (every part of the question must be
supported). The gate abstains when confidence is below a threshold that is tuned on the dev split
only (``tune_threshold``) and then frozen for test and runtime.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from insurance_policy_rag.generate.evidence import units_from_parent
from insurance_policy_rag.generate.schema import (
    ABSTAIN_MESSAGE,
    AnswerSentence,
    Citation,
    PipelineResponse,
)
from insurance_policy_rag.models import Parent
from insurance_policy_rag.providers.local_grounded import alignment
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis

DEFAULT_THRESHOLD = 0.5
THRESHOLD_FILE = "abstention_threshold.json"


def _evidence_text(c: Citation, parents: dict[str, Parent]) -> tuple[str, str]:
    """(evidence text, title) for a citation: the full evidence unit it points into (a table row
    with its header, a sentence), falling back to the quoted span."""
    parent = parents.get(c.chunk_id)
    if parent is not None:
        for u in units_from_parent(parent):
            if u.span_start <= c.span_start < max(u.span_end, u.span_start + 1):
                return u.rendered, f"{u.section_path} {u.caption}"
    return c.quote_span, c.section_path


def answer_confidence(
    analysis: QueryAnalysis,
    sentences: list[AnswerSentence],
    idf: Callable[[str], float],
    parents: dict[str, Parent] | None = None,
) -> float:
    if not sentences:
        return 0.0
    parents = parents or {}
    scores = []
    for i, sub in enumerate(analysis.subqueries):
        candidates = [s for s in sentences if s.subquery == i] or [
            s for s in sentences if s.subquery is None
        ]
        best = 0.0
        for s in candidates:
            for c in s.citations:
                text, title = _evidence_text(c, parents)
                best = max(best, alignment(sub.terms, text, title, idf))
        scores.append(best)
    return round(min(scores), 4) if scores else 0.0


def apply_gate(resp: PipelineResponse, threshold: float) -> PipelineResponse:
    """Return a copy of ``resp`` with the answer withheld if confidence is below ``threshold``.
    A premise correction is still returned: the correction is itself verified evidence."""
    if resp.abstained or resp.confidence is None or resp.confidence >= threshold:
        return resp
    out = resp.model_copy(deep=True)
    out.pruned = [*out.pruned, *out.sentences]
    out.sentences = []
    if out.premise_correction is not None:
        out.answer = out.premise_correction.text
        return out
    out.abstained = True
    out.abstain_reason = "low_confidence"
    out.answer = ABSTAIN_MESSAGE
    return out


def abstention_f1(results: Iterable[dict[str, Any]]) -> tuple[float, float, float]:
    should = {"unanswerable", "out_of_scope"}
    rs = list(results)
    tp = sum(1 for r in rs if r["abstained"] and r["category"] in should)
    n_abst = sum(1 for r in rs if r["abstained"])
    n_should = sum(1 for r in rs if r["category"] in should)
    p = tp / n_abst if n_abst else 0.0
    r = tp / n_should if n_should else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return f1, p, r


def tune_threshold(
    graded_at: Callable[[float], list[dict[str, Any]]],
    candidates: Iterable[float],
) -> dict[str, Any]:
    """Pick the threshold maximising abstention F1 on dev; ties go to the lowest threshold (the
    highest coverage). ``graded_at(t)`` returns graded dev results with the gate at ``t``."""
    best: dict[str, Any] | None = None
    sweep = []
    for t in sorted(set(candidates)):
        res = graded_at(t)
        f1, p, r = abstention_f1(res)
        coverage = sum(not x["abstained"] for x in res) / len(res)
        sweep.append(
            {
                "threshold": t,
                "f1": round(f1, 4),
                "precision": round(p, 4),
                "recall": round(r, 4),
                "coverage": round(coverage, 4),
            }
        )
        if best is None or f1 > best["f1"] + 1e-12:
            best = sweep[-1]
    assert best is not None
    return {
        "threshold": best["threshold"],
        "objective": "abstention_f1",
        "tuned_on": "dev",
        "dev_at_threshold": best,
        "sweep": sweep,
    }


def load_threshold(path: Path) -> float | None:
    if not path.exists():
        return None
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])
