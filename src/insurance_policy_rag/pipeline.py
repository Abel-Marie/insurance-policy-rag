"""End-to-end question answering: scope guard → retrieve → generate (→ verify) → respond."""

from __future__ import annotations

import time
from typing import Any

from insurance_policy_rag.config import Settings, get_settings
from insurance_policy_rag.generate.schema import (
    ABSTAIN_MESSAGE,
    DECLINE_MESSAGE,
    DraftAnswer,
    PipelineResponse,
)
from insurance_policy_rag.models import Parent
from insurance_policy_rag.providers.base import GenerationProvider, make_contexts
from insurance_policy_rag.providers.local_grounded import LocalGroundedProvider
from insurance_policy_rag.retrieve.hybrid import HybridRetriever, RetrievalResult, build_retriever
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis, analyze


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


class RagPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        provider: GenerationProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.settings = settings or get_settings()
        self.provider: GenerationProvider = provider or LocalGroundedProvider(
            retriever.lexicon, retriever.bm25.idf_of
        )

    def analyze(self, question: str) -> QueryAnalysis:
        return analyze(question, self.retriever.lexicon)

    def answer(self, question: str) -> PipelineResponse:
        start = time.perf_counter()
        analysis = self.analyze(question)
        if analysis.out_of_scope:
            return self._finish(question, None, None, start, abstain_reason="out_of_scope")
        retrieval = self.retriever.retrieve(analysis)
        return self.answer_with_parents(question, retrieval.parents, analysis, retrieval, start)

    def answer_with_parents(
        self,
        question: str,
        parents: list[Parent],
        analysis: QueryAnalysis | None = None,
        retrieval: RetrievalResult | None = None,
        start: float | None = None,
    ) -> PipelineResponse:
        """Generate from given parents (also used by the oracle and null sanity checks)."""
        start = time.perf_counter() if start is None else start
        analysis = analysis or self.analyze(question)
        if not parents:
            return self._finish(question, None, retrieval, start, abstain_reason="no_context")
        draft = self.provider.generate(question, analysis, make_contexts(parents))
        return self._finish(question, draft, retrieval, start)

    def _finish(
        self,
        question: str,
        draft: DraftAnswer | None,
        retrieval: RetrievalResult | None,
        start: float,
        abstain_reason: str | None = None,
    ) -> PipelineResponse:
        sentences = draft.sentences if draft else []
        if draft is not None and draft.abstained and abstain_reason is None:
            abstain_reason = "generator"
        abstained = abstain_reason is not None or not sentences
        if abstained:
            message = DECLINE_MESSAGE if abstain_reason == "out_of_scope" else ABSTAIN_MESSAGE
            sentences = []
        else:
            message = " ".join(s.text for s in sentences)
        return PipelineResponse(
            question=question,
            answer=message,
            sentences=sentences,
            abstained=abstained,
            abstain_reason=abstain_reason or ("no_supported_claims" if abstained else None),
            provider=draft.provider if draft else self.provider.name,
            latency_ms=(time.perf_counter() - start) * 1000,
            retrieved=_trace(retrieval),
        )


def build_pipeline(settings: Settings | None = None, strategy: str | None = None) -> RagPipeline:
    settings = settings or get_settings()
    return RagPipeline(build_retriever(settings, strategy), settings=settings)
