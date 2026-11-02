"""Anthropic Messages API provider (``anthropic`` extra; needs credentials in the environment).

Defaults to ``claude-sonnet-5-5`` (configurable via ``IPR_ANTHROPIC_MODEL``; e.g.
``claude-opus-5-5`` or ``claude-haiku-5-5``). Thinking and sampling parameters are left at the
model defaults. On the direct Claude API, server-side refusal fallbacks are enabled
(``fallbacks="default"``); a refused request is returned as an abstention.
"""

from __future__ import annotations

from typing import Any

from insurance_policy_rag.generate.citation_mapper import map_citations
from insurance_policy_rag.generate.prompts import SYSTEM_PROMPT, user_prompt
from insurance_policy_rag.generate.schema import DraftAnswer
from insurance_policy_rag.providers.base import Context
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def response_text(response: Any) -> str | None:
    """Text of a Messages API response, or None when the model refused."""
    if getattr(response, "stop_reason", None) == "refusal":
        return None
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")


class AnthropicDirectProvider:
    name = "anthropic_direct"

    def __init__(
        self, model: str = "claude-sonnet-5-5", client: Any = None, max_tokens: int = 16000
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    def generate(
        self, question: str, analysis: QueryAnalysis, contexts: list[Context]
    ) -> DraftAnswer:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt(question, contexts)}],
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        text = response_text(response)
        if text is None:
            return DraftAnswer(sentences=[], abstained=True, provider=self.name, model=self.model)
        return map_citations(text, contexts, self.name, self.model)
