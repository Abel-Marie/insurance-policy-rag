"""Runtime configuration (environment variables prefixed with ``IPR_``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]

ProviderName = Literal["local_grounded", "anthropic_direct", "azure_openai", "bedrock_claude"]
IndexBackend = Literal["local", "qdrant", "azure_search", "pgvector"]
ChunkerName = Literal["section", "naive"]


class Settings(BaseSettings):
    """All settings have offline-safe defaults; cloud settings are only read by their adapters."""

    model_config = SettingsConfigDict(env_prefix="IPR_", env_file=".env", extra="ignore")

    data_dir: Path = REPO_ROOT / "data"
    corpus_manifest: Path = REPO_ROOT / "corpus" / "manifest.yaml"
    evals_dir: Path = REPO_ROOT / "evals"
    seed: int = 20261102

    # Retrieval
    chunker: ChunkerName = "section"
    child_target_words: int = 90
    naive_chunk_words: int = 90
    naive_overlap_words: int = 15
    retrieve_top_k: int = 50
    rerank_top_k: int = 8
    rrf_k: int = 60
    embedding_dim: int = 256

    # Generation / verification
    provider: ProviderName = "local_grounded"
    index_backend: IndexBackend = "local"
    anthropic_model: str = "claude-sonnet-5-5"
    judge_model: str = "claude-haiku-5-5"
    verify: bool = True
    abstain_threshold: float | None = Field(
        default=None, description="Overrides the dev-tuned threshold in evals/results when set."
    )

    # Audit
    audit_log_path: Path = REPO_ROOT / "data" / "audit" / "queries.jsonl"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"


def get_settings() -> Settings:
    return Settings()
