"""Build the configured generation provider (``IPR_PROVIDER``)."""

from __future__ import annotations

from insurance_policy_rag.config import Settings
from insurance_policy_rag.providers.base import GenerationProvider
from insurance_policy_rag.providers.local_grounded import LocalGroundedProvider
from insurance_policy_rag.retrieve.hybrid import HybridRetriever


def make_provider(settings: Settings, retriever: HybridRetriever) -> GenerationProvider:
    if settings.provider == "local_grounded":
        return LocalGroundedProvider(retriever.lexicon, retriever.bm25.idf_of)
    if settings.provider == "anthropic_direct":
        from insurance_policy_rag.providers.anthropic_direct import AnthropicDirectProvider

        return AnthropicDirectProvider(model=settings.anthropic_model)
    if settings.provider == "azure_openai":
        from insurance_policy_rag.providers.azure_openai import AzureOpenAIProvider

        return AzureOpenAIProvider()
    if settings.provider == "bedrock_claude":
        from insurance_policy_rag.providers.bedrock_claude import BedrockClaudeProvider

        return BedrockClaudeProvider()
    raise ValueError(f"unknown provider {settings.provider!r}")
