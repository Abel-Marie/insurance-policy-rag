from __future__ import annotations

import pytest

from insurance_policy_rag.config import Settings


def test_defaults_are_offline() -> None:
    s = Settings()
    assert s.provider == "local_grounded"
    assert s.index_backend == "local"
    assert s.rerank_top_k <= s.retrieve_top_k
    assert s.corpus_dir.name == "corpus"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IPR_CHUNKER", "naive")
    monkeypatch.setenv("IPR_RERANK_TOP_K", "5")
    s = Settings()
    assert s.chunker == "naive"
    assert s.rerank_top_k == 5
