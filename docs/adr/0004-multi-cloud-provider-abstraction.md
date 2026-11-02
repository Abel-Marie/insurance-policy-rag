# ADR 0004: One provider interface for generation and one for vector indexes

- Status: accepted
- Date: 2026-11-02

## Context

The same assistant has to run in three settings: offline CI with no credentials, an Azure
deployment (Azure OpenAI + Azure AI Search) and an AWS deployment (Bedrock Claude + RDS
PostgreSQL with pgvector). Retrieval, verification, abstention and evaluation logic must not fork
per cloud, and CI must not depend on any paid endpoint.

## Decision

- `providers/base.py` defines `GenerationProvider.generate(question, contexts) -> DraftAnswer`
  returning the sentence-level citation schema (ADR 0002). Implementations:
  - `local_grounded` — deterministic extractive citation synthesizer; the default, used by CI and
    every number in the README;
  - `anthropic_direct` — Anthropic Messages API (default model `claude-sonnet-5-5`, configurable);
  - `azure_openai` — `openai.AzureOpenAI` chat completions against a deployment name;
  - `bedrock_claude` — `anthropic.AnthropicBedrock` (falls back to `boto3` `bedrock-runtime`).
  All LLM providers share one prompt and one JSON parser.
- `index/` defines `VectorStore.upsert/search`. Implementations: in-process NumPy (default),
  Qdrant, Azure AI Search, pgvector. BM25 stays in-process because the corpus is small; managed
  backends could replace it with their own keyword search.
- Cloud SDKs are optional extras, imported lazily; adapters accept an injected client so contract
  tests run with mocks.
- The verifier and the abstention gate sit *after* the provider, so every provider is held to the
  same faithfulness checks.

## Consequences

- Switching cloud is configuration (`IPR_PROVIDER`, `IPR_INDEX_BACKEND`), not code.
- Cross-provider latency/faithfulness comparison is possible with `evals/run.py --provider`, but
  only providers with credentials can be benchmarked; this repository reports `local_grounded`
  only and labels the others as implemented-but-not-benchmarked.
- Adapters are thin by design: authentication, retries and quotas follow each SDK's defaults.
