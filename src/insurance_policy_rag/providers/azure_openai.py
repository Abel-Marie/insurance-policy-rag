"""Azure OpenAI chat-completions provider (``azure`` extra; endpoint/key/deployment from env).

The deployment name is the model identifier on Azure. JSON mode is requested so the shared
citation mapper can parse the answer.
"""

from __future__ import annotations

import os
from typing import Any

from insurance_policy_rag.generate.citation_mapper import map_citations
from insurance_policy_rag.generate.prompts import SYSTEM_PROMPT, user_prompt
from insurance_policy_rag.generate.schema import DraftAnswer
from insurance_policy_rag.providers.base import Context
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis


class AzureOpenAIProvider:
    name = "azure_openai"

    def __init__(self, deployment: str | None = None, client: Any = None) -> None:
        self.deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
        if client is None:
            from openai import AzureOpenAI

            client = AzureOpenAI(
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_key=os.environ["AZURE_OPENAI_API_KEY"],
                api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            )
        self.client = client

    def generate(
        self, question: str, analysis: QueryAnalysis, contexts: list[Context]
    ) -> DraftAnswer:
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt(question, contexts)},
            ],
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content or ""
        return map_citations(text, contexts, self.name, self.deployment)
