"""Claude on Amazon Bedrock (``aws`` extra; standard AWS credential chain).

Uses the Anthropic SDK's Bedrock Mantle client (Messages API surface). Bedrock model IDs carry an
``anthropic.`` prefix. Server-side refusal fallbacks are not available on Bedrock; a refusal is
returned as an abstention.
"""

from __future__ import annotations

import os
from typing import Any

from insurance_policy_rag.generate.citation_mapper import map_citations
from insurance_policy_rag.generate.prompts import SYSTEM_PROMPT, user_prompt
from insurance_policy_rag.generate.schema import DraftAnswer
from insurance_policy_rag.providers.anthropic_direct import response_text
from insurance_policy_rag.providers.base import Context
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis


class BedrockClaudeProvider:
    name = "bedrock_claude"

    def __init__(
        self,
        model: str | None = None,
        region: str | None = None,
        client: Any = None,
        max_tokens: int = 16000,
    ) -> None:
        self.model = model or os.environ.get("BEDROCK_MODEL_ID") or "anthropic.claude-sonnet-5-5"
        if client is None:
            from anthropic import AnthropicBedrockMantle

            client = AnthropicBedrockMantle(
                aws_region=region or os.environ.get("AWS_REGION", "us-east-1")
            )
        self.client = client
        self.max_tokens = max_tokens

    def generate(
        self, question: str, analysis: QueryAnalysis, contexts: list[Context]
    ) -> DraftAnswer:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt(question, contexts)}],
        )
        text = response_text(response)
        if text is None:
            return DraftAnswer(sentences=[], abstained=True, provider=self.name, model=self.model)
        return map_citations(text, contexts, self.name, self.model)
