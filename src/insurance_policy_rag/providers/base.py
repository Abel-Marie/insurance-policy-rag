"""Generation provider interface (ADR 0004)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from insurance_policy_rag.generate.schema import DraftAnswer
from insurance_policy_rag.models import Parent
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis


@dataclass
class Context:
    """A parent section handed to the generator, with a stable ID the model can cite."""

    context_id: str
    parent: Parent
    rank: int


class GenerationProvider(Protocol):
    name: str

    def generate(
        self, question: str, analysis: QueryAnalysis, contexts: list[Context]
    ) -> DraftAnswer: ...


def make_contexts(parents: list[Parent]) -> list[Context]:
    return [Context(f"C{i + 1}", p, i) for i, p in enumerate(parents)]
