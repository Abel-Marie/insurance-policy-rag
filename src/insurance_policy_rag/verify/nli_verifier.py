"""Claim-level entailment scoring against the cited evidence (ADR 0003).

:class:`LexicalEntailmentScorer` is the offline default. It is **rule-based and lexical, not an NLI
model**. For a claim and the passage it cites it checks:

1. *entity consistency* — every product / insurer / jurisdiction / document named in the claim
   must be one the cited document belongs to (catches values misattributed across products);
2. *numeric agreement* — every number in the claim must appear in one evidence unit (a sentence or
   a table row with its header) of the cited passage;
3. *content coverage* — the share of the claim's content words found in that unit (plus section
   title / table caption);
4. *polarity* — a negation cue present on one side only halves the score.

The score is in [0, 1]; claims at or above ``threshold`` are supported.

:class:`CrossEncoderNLIScorer` wraps an NLI cross-encoder (``neural`` extra) behind the same
interface, and :class:`JudgeFallback` re-checks borderline claims with an LLM judge of a different
model family when one is configured. Neither runs in the offline default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from insurance_policy_rag.generate.evidence import units_from_parent
from insurance_policy_rag.models import Parent
from insurance_policy_rag.retrieve.entities import EntityLexicon
from insurance_policy_rag.text import content_terms, extract_numbers

_FRAME = frozenset({"under", "accord", "according", "per", "correction", "premise"})
_NEGATION = re.compile(r"\b(?:not|no|never|without|cannot|none)\b", re.IGNORECASE)


@dataclass
class EntailmentResult:
    score: float
    supported: bool
    reason: str


class EntailmentScorer(Protocol):
    threshold: float

    def score(self, claim: str, cited_doc: str, passage: Parent) -> EntailmentResult: ...


class LexicalEntailmentScorer:
    """Rule-based lexical entailment scorer (offline substitute for an NLI model)."""

    def __init__(self, lexicon: EntityLexicon, threshold: float = 0.6) -> None:
        self.lexicon = lexicon
        self.threshold = threshold

    def score(self, claim: str, cited_doc: str, passage: Parent) -> EntailmentResult:
        wrong = [m.surface for m in self.lexicon.find(claim) if cited_doc not in m.entity.doc_ids]
        if wrong:
            return EntailmentResult(0.0, False, f"entity mismatch: '{wrong[0]}' vs {cited_doc}")
        stripped = self.lexicon.strip_mentions(claim)
        numbers = set(extract_numbers(stripped))
        terms = [t for t in content_terms(stripped) if t not in _FRAME]
        claim_neg = bool(_NEGATION.search(stripped))
        best = 0.0
        best_reason = "no evidence unit contains the claim's numbers"
        for unit in units_from_parent(passage):
            unit_text = f"{unit.rendered} {unit.caption} {unit.section_path}"
            if not numbers <= set(extract_numbers(unit_text)):
                continue
            stems = set(content_terms(unit_text))
            cov = sum(t in stems for t in terms) / len(terms) if terms else 1.0
            if claim_neg != bool(_NEGATION.search(unit.rendered)):
                cov *= 0.5
                reason = f"polarity mismatch (coverage {cov:.2f})"
            else:
                reason = f"coverage {cov:.2f}"
            if cov > best:
                best, best_reason = cov, reason
        return EntailmentResult(round(best, 4), best >= self.threshold, best_reason)


class CrossEncoderNLIScorer:
    """NLI cross-encoder adapter (``neural`` extra). Score = P(entailment)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        model: Any = None,
        entail_index: int = 1,
        threshold: float = 0.5,
    ) -> None:
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name)
        self.model = model
        self.entail_index = entail_index
        self.threshold = threshold

    def score(self, claim: str, cited_doc: str, passage: Parent) -> EntailmentResult:
        import numpy as np

        logits = np.asarray(self.model.predict([(passage.text, claim)]), dtype=float)[0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        p = float(probs[self.entail_index])
        return EntailmentResult(round(p, 4), p >= self.threshold, f"nli p_entail={p:.2f}")


class Judge(Protocol):
    def judge(self, claim: str, evidence: str) -> bool: ...


class JudgeFallback:
    """Wrap a scorer; send borderline claims to an LLM judge of a different model family."""

    def __init__(
        self, scorer: EntailmentScorer, judge: Judge | None, band: tuple[float, float] = (0.4, 0.6)
    ) -> None:
        self.scorer = scorer
        self.judge = judge
        self.band = band
        self.threshold = scorer.threshold

    def score(self, claim: str, cited_doc: str, passage: Parent) -> EntailmentResult:
        res = self.scorer.score(claim, cited_doc, passage)
        lo, hi = self.band
        if self.judge is None or not (lo <= res.score < hi) or res.reason.startswith("entity"):
            return res
        ok = self.judge.judge(claim, passage.text)
        return EntailmentResult(res.score, ok, f"judge={'yes' if ok else 'no'} ({res.reason})")
