"""Answer schema with first-class sentence-level citations (ADR 0002)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ABSTAIN_MESSAGE = "I cannot verify that from the provided policy documents."
CORRECTION_PREFIX = "The premise is not supported by the documents: "
DECLINE_MESSAGE = (
    "I can explain what the policy documents say, but I cannot give personalised financial "
    "advice. A licensed financial professional can help you decide whether a product suits you."
)


class Citation(BaseModel):
    doc_id: str
    form_number: str
    page: int
    section_path: str
    chunk_id: str = Field(description="parent (section) chunk the quote comes from")
    quote_span: str = Field(description="verbatim supporting text")
    span_start: int = 0
    span_end: int = 0


class AnswerSentence(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    role: Literal["answer", "premise_correction"] = "answer"
    subquery: int | None = None


class DraftAnswer(BaseModel):
    """What a generation provider returns, before verification."""

    sentences: list[AnswerSentence]
    abstained: bool = False
    provider: str
    model: str | None = None
    raw: str | None = None


class ClaimVerdict(BaseModel):
    sentence_index: int
    claim: str
    supported: bool
    score: float
    reason: str
    cited_docs: list[str] = Field(default_factory=list)


class PipelineResponse(BaseModel):
    question: str
    answer: str
    sentences: list[AnswerSentence]
    abstained: bool
    abstain_reason: str | None = None
    premise_correction: AnswerSentence | None = None
    claims: list[ClaimVerdict] = Field(default_factory=list)
    pruned: list[AnswerSentence] = Field(default_factory=list)
    confidence: float | None = None
    verified: bool = False
    provider: str = "local_grounded"
    latency_ms: float = 0.0
    retrieved: list[dict[str, Any]] = Field(default_factory=list)

    def render(self) -> str:
        """Plain-text rendering with bracketed citations."""
        lines = []
        for s in ([self.premise_correction] if self.premise_correction else []) + self.sentences:
            cites = "; ".join(
                f"{c.doc_id}, p. {c.page}, {c.section_path.split(' > ')[-1]}" for c in s.citations
            )
            lines.append(f"{s.text} [{cites}]" if cites else s.text)
        return " ".join(lines) if lines else self.answer
