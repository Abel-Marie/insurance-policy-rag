from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from insurance_policy_rag.config import Settings
from insurance_policy_rag.ingest.corpus_builder import build_corpus
from insurance_policy_rag.ingest.parser import parse_corpus
from insurance_policy_rag.models import ParsedDocument
from insurance_policy_rag.retrieve.hybrid import HybridRetriever, build_retriever


@pytest.fixture(scope="session")
def built(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    """Build the full synthetic corpus once per test session into a temp dir."""
    out = tmp_path_factory.mktemp("corpus")
    entries, truth = build_corpus(out, seed=20261102)
    return out, entries, truth


@pytest.fixture(scope="session")
def parsed(built: tuple[Path, list[dict[str, Any]], dict[str, Any]]) -> list[ParsedDocument]:
    out, entries, _ = built
    return parse_corpus(out, entries)


@pytest.fixture(scope="session")
def retriever(
    built: tuple[Path, list[dict[str, Any]], dict[str, Any]], parsed: list[ParsedDocument]
) -> HybridRetriever:
    _, entries, _ = built
    return build_retriever(Settings(), "section", (parsed, entries))
