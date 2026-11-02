"""False-premise detection and correction.

A premise ("Since the Horizon VA has no surrender charge in contract year 3, ...") is extracted by
query analysis. The checker:

1. reads the *asserted value*: an explicit number ("only 5 days", "five years") or a zero claim
   ("no surrender charge", "charge no interest");
2. retrieves evidence for the premise clause and selects the best evidence unit with the same
   scorer the local generator uses;
3. compares: the premise is **contradicted** when a well-aligned unit states a different value,
   **supported** when it states the asserted value, and **unverifiable** otherwise (no value
   asserted, or no evidence aligned well enough). Only contradicted premises produce a correction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from insurance_policy_rag.generate.evidence import EvidenceUnit, units_from_parent
from insurance_policy_rag.generate.schema import CORRECTION_PREFIX, AnswerSentence
from insurance_policy_rag.providers.base import make_contexts
from insurance_policy_rag.providers.local_grounded import LocalGroundedProvider, compose
from insurance_policy_rag.retrieve.hybrid import HybridRetriever
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis, SubQuery, analyze
from insurance_policy_rag.text import extract_numbers, label_matches, normalize_numbers

_ZERO = re.compile(
    r"\b(?:no|zero|without(?: an?| any)?|not have an?|charges? no|has no|have no)\s+"
    r"(?:[\w&-]+\s+){0,5}?(?:charge|fee|interest|load|penalty|surrender charge|"
    r"withdrawal charge|period)s?\b",
    re.IGNORECASE,
)
MIN_ALIGNMENT = 0.5
CANDIDATES = 5


@dataclass
class PremiseCheck:
    premise: str
    status: str  # "contradicted" | "supported" | "unverifiable"
    asserted: list[float]
    evidence: EvidenceUnit | None = None
    correction: AnswerSentence | None = None
    alignment: float = 0.0


def asserted_values(premise: str, analysis: QueryAnalysis, lexicon_strip: str) -> list[float]:
    if _ZERO.search(premise):
        return [0.0]
    slot_values = {float(v) for s in analysis.subqueries for v in s.slots.values()}
    nums = [n for n in extract_numbers(normalize_numbers(lexicon_strip)) if n not in slot_values]
    return nums


class PremiseChecker:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever
        self.selector = LocalGroundedProvider(retriever.lexicon, retriever.bm25.idf_of)

    def check(self, analysis: QueryAnalysis) -> PremiseCheck | None:
        premise = analysis.premise
        if not premise:
            return None
        lex = self.retriever.lexicon
        p_analysis = analyze(premise, lex)
        if p_analysis.subject is None and analysis.subject is not None:
            for s in p_analysis.subqueries:
                s.subject = analysis.subject
        asserted = asserted_values(premise, p_analysis, lex.strip_mentions(premise))
        if not asserted:
            return PremiseCheck(premise, "unverifiable", [])
        drop = {str(int(a)) if a == int(a) else f"{a:g}" for a in asserted}
        sub: SubQuery = p_analysis.subqueries[0]
        sub.terms = [t for t in sub.terms if t not in drop and t not in {"only", "zero"}]
        sub.expects_number = True
        result = self.retriever.retrieve(p_analysis)
        units = [
            u for c in make_contexts(result.parents) for u in units_from_parent(c.parent, c.rank)
        ]
        scored = []
        for u in units:
            total, cov = self.selector.score(u, sub)
            if cov < MIN_ALIGNMENT:
                continue
            values = self._values(u, sub)
            if values is None:  # table row for a different year/age than the premise names
                continue
            scored.append((total, cov, u, values))
        scored.sort(key=lambda x: -x[0])
        candidates = [c for c in scored if c[3]][:CANDIDATES]
        if not candidates:
            return PremiseCheck(premise, "unverifiable", asserted)
        # Conservative: any well-aligned candidate stating the asserted value supports it.
        for _, cov, unit, values in candidates:
            if any(a in values for a in asserted):
                return PremiseCheck(premise, "supported", asserted, unit, alignment=cov)
        _, cov, unit, _ = candidates[0]
        correction = AnswerSentence(
            text=f"{CORRECTION_PREFIX}{compose(unit, sub.subject)}",
            citations=[unit.citation()],
            role="premise_correction",
        )
        return PremiseCheck(premise, "contradicted", asserted, unit, correction, cov)

    def _values(self, unit: EvidenceUnit, sub: SubQuery) -> set[float] | None:
        values = set(extract_numbers(self.retriever.lexicon.strip_mentions(unit.rendered)))
        if unit.kind == "row" and unit.cells:
            label = unit.cells[0]
            values -= set(extract_numbers(label))
            if sub.slots and not any(label_matches(label, v) for v in sub.slots.values()):
                return None
        return values
