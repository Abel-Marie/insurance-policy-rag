"""End-to-end question answering.

scope guard → retrieve → generate → [verify claims → check premise → abstention gate] → respond

Verification (ADR 0003) is on by default; ``answer(question, verify=False)`` gives the unverified
baseline used in the evaluation.
"""

from __future__ import annotations

import time
from typing import Any

from insurance_policy_rag.audit.logger import AuditLogger
from insurance_policy_rag.config import Settings, get_settings
from insurance_policy_rag.generate.schema import (
    ABSTAIN_MESSAGE,
    DECLINE_MESSAGE,
    AnswerSentence,
    ClaimVerdict,
    DraftAnswer,
    PipelineResponse,
)
from insurance_policy_rag.models import Parent
from insurance_policy_rag.providers.base import GenerationProvider, make_contexts
from insurance_policy_rag.providers.factory import make_provider
from insurance_policy_rag.providers.local_grounded import LocalGroundedProvider
from insurance_policy_rag.retrieve.hybrid import HybridRetriever, RetrievalResult, build_retriever
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis, analyze
from insurance_policy_rag.verify.abstention import (
    DEFAULT_THRESHOLD,
    THRESHOLD_FILE,
    answer_confidence,
    apply_gate,
    load_threshold,
)
from insurance_policy_rag.verify.verifier import VerificationOptions, Verifier


def _trace(result: RetrievalResult | None) -> list[dict[str, Any]]:
    if result is None:
        return []
    return [
        {
            "chunk_id": c.chunk.chunk_id,
            "doc_id": c.chunk.doc_id,
            "page": c.chunk.page,
            "section_path": c.chunk.section_path,
            "score": round(c.score, 4),
        }
        for c in result.merged
    ]


def resolve_threshold(settings: Settings) -> float:
    """Explicit setting > dev-tuned value in evals/results > default."""
    if settings.abstain_threshold is not None:
        return settings.abstain_threshold
    tuned = load_threshold(settings.evals_dir / "results" / THRESHOLD_FILE)
    return tuned if tuned is not None else DEFAULT_THRESHOLD


class RagPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        provider: GenerationProvider | None = None,
        settings: Settings | None = None,
        verifier: Verifier | None = None,
        threshold: float | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self.retriever = retriever
        self.settings = settings or get_settings()
        self.provider: GenerationProvider = provider or LocalGroundedProvider(
            retriever.lexicon, retriever.bm25.idf_of
        )
        self.verifier = verifier or Verifier(retriever)
        self.threshold = threshold if threshold is not None else resolve_threshold(self.settings)
        self.audit = audit

    def analyze(self, question: str) -> QueryAnalysis:
        return analyze(question, self.retriever.lexicon)

    def answer(
        self,
        question: str,
        verify: bool | None = None,
        options: VerificationOptions | None = None,
    ) -> PipelineResponse:
        resp = self._answer(question, verify, options)
        if self.audit is not None:
            self.audit.record(resp)
        return resp

    def _answer(
        self,
        question: str,
        verify: bool | None,
        options: VerificationOptions | None,
    ) -> PipelineResponse:
        start = time.perf_counter()
        analysis = self.analyze(question)
        verify = self.settings.verify if verify is None else verify
        if analysis.out_of_scope:
            return self._abstain(question, None, start, "out_of_scope")
        retrieval = self.retriever.retrieve(analysis)
        return self.answer_with_parents(
            question, retrieval.parents, analysis, retrieval, start, verify, options
        )

    def answer_with_parents(
        self,
        question: str,
        parents: list[Parent],
        analysis: QueryAnalysis | None = None,
        retrieval: RetrievalResult | None = None,
        start: float | None = None,
        verify: bool = False,
        options: VerificationOptions | None = None,
    ) -> PipelineResponse:
        """Generate (and optionally verify) from given parents; also used by oracle/null runs."""
        start = time.perf_counter() if start is None else start
        analysis = analysis or self.analyze(question)
        if not parents:
            return self._abstain(question, retrieval, start, "no_context")
        draft = self.provider.generate(question, analysis, make_contexts(parents))
        if not verify:
            return self._unverified(question, analysis, draft, retrieval, start)
        return self._verified(
            question, analysis, draft, parents, retrieval, start, options or VerificationOptions()
        )

    # -- response assembly --------------------------------------------------------------------
    def _abstain(
        self, question: str, retrieval: RetrievalResult | None, start: float, reason: str
    ) -> PipelineResponse:
        return PipelineResponse(
            question=question,
            answer=DECLINE_MESSAGE if reason == "out_of_scope" else ABSTAIN_MESSAGE,
            sentences=[],
            abstained=True,
            abstain_reason=reason,
            provider=self.provider.name,
            latency_ms=(time.perf_counter() - start) * 1000,
            retrieved=_trace(retrieval),
        )

    def _unverified(
        self,
        question: str,
        analysis: QueryAnalysis,
        draft: DraftAnswer,
        retrieval: RetrievalResult | None,
        start: float,
    ) -> PipelineResponse:
        if draft.abstained or not draft.sentences:
            return self._abstain(question, retrieval, start, "generator")
        return PipelineResponse(
            question=question,
            answer=" ".join(s.text for s in draft.sentences),
            sentences=draft.sentences,
            abstained=False,
            confidence=answer_confidence(
                analysis, draft.sentences, self.retriever.bm25.idf_of, self.retriever.parents
            ),
            provider=draft.provider,
            latency_ms=(time.perf_counter() - start) * 1000,
            retrieved=_trace(retrieval),
        )

    def _verified(
        self,
        question: str,
        analysis: QueryAnalysis,
        draft: DraftAnswer,
        parents: list[Parent],
        retrieval: RetrievalResult | None,
        start: float,
        options: VerificationOptions,
    ) -> PipelineResponse:
        contexts = {p.parent_id: p for p in parents}
        kept: list[AnswerSentence] = list(draft.sentences)
        pruned: list[AnswerSentence] = []
        verdicts: list[ClaimVerdict] = []
        if options.claims:
            kept, pruned, verdicts = self.verifier.verify_sentences(draft.sentences, contexts)
        correction: AnswerSentence | None = None
        if options.premise and analysis.premise:
            check = self.verifier.check_premise(analysis)
            if check is not None and check.correction is not None:
                ok, _, cv = self.verifier.verify_sentences(
                    [check.correction], {}, offset=len(draft.sentences)
                )
                verdicts += cv
                correction = check.correction if ok else None
        confidence = answer_confidence(
            analysis, kept, self.retriever.bm25.idf_of, self.retriever.parents
        )
        if kept:
            answer = " ".join(s.text for s in kept)
        elif correction is not None:
            answer = correction.text
        else:
            answer = ABSTAIN_MESSAGE
        abstained = not kept and correction is None
        resp = PipelineResponse(
            question=question,
            answer=answer,
            sentences=kept,
            abstained=abstained,
            abstain_reason="no_supported_claims" if abstained else None,
            premise_correction=correction,
            claims=verdicts,
            pruned=pruned,
            confidence=confidence,
            verified=True,
            provider=draft.provider,
            retrieved=_trace(retrieval),
        )
        if options.gate:
            resp = apply_gate(resp, self.threshold)
        resp.latency_ms = (time.perf_counter() - start) * 1000
        return resp


def build_pipeline(settings: Settings | None = None, strategy: str | None = None) -> RagPipeline:
    settings = settings or get_settings()
    retriever = build_retriever(settings, strategy)
    return RagPipeline(retriever, make_provider(settings, retriever), settings=settings)
