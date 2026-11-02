"""Verification stage: claim-level entailment, pruning, false-premise correction (ADR 0003)."""

from __future__ import annotations

from dataclasses import dataclass

from insurance_policy_rag.generate.schema import AnswerSentence, ClaimVerdict
from insurance_policy_rag.models import Parent
from insurance_policy_rag.retrieve.hybrid import HybridRetriever
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis
from insurance_policy_rag.verify.claim_splitter import split_claims
from insurance_policy_rag.verify.nli_verifier import (
    EntailmentResult,
    EntailmentScorer,
    LexicalEntailmentScorer,
)
from insurance_policy_rag.verify.premise import PremiseCheck, PremiseChecker


@dataclass
class VerificationOptions:
    claims: bool = True
    premise: bool = True
    gate: bool = True


class Verifier:
    def __init__(self, retriever: HybridRetriever, scorer: EntailmentScorer | None = None) -> None:
        self.scorer: EntailmentScorer = scorer or LexicalEntailmentScorer(retriever.lexicon)
        self.premise_checker = PremiseChecker(retriever)
        self.parents = retriever.parents

    def _score_claim(
        self, claim: str, sentence: AnswerSentence, contexts: dict[str, Parent]
    ) -> EntailmentResult:
        best: EntailmentResult | None = None
        for cit in sentence.citations:
            parent = contexts.get(cit.chunk_id) or self.parents.get(cit.chunk_id)
            if parent is None or parent.doc_id != cit.doc_id:
                res = EntailmentResult(0.0, False, f"citation {cit.chunk_id} not in context")
            else:
                res = self.scorer.score(claim, cit.doc_id, parent)
            if (
                best is None
                or (res.supported and not best.supported)
                or (res.supported == best.supported and res.score > best.score)
            ):
                best = res
        return best or EntailmentResult(0.0, False, "no citation")

    def verify_sentences(
        self, sentences: list[AnswerSentence], contexts: dict[str, Parent], offset: int = 0
    ) -> tuple[list[AnswerSentence], list[AnswerSentence], list[ClaimVerdict]]:
        kept: list[AnswerSentence] = []
        pruned: list[AnswerSentence] = []
        verdicts: list[ClaimVerdict] = []
        for i, s in enumerate(sentences):
            ok = True
            for claim in split_claims(s.text):
                res = self._score_claim(claim, s, contexts)
                verdicts.append(
                    ClaimVerdict(
                        sentence_index=offset + i,
                        claim=claim,
                        supported=res.supported,
                        score=res.score,
                        reason=res.reason,
                        cited_docs=[c.doc_id for c in s.citations],
                    )
                )
                ok = ok and res.supported
            (kept if ok else pruned).append(s)
        return kept, pruned, verdicts

    def check_premise(self, analysis: QueryAnalysis) -> PremiseCheck | None:
        return self.premise_checker.check(analysis)
