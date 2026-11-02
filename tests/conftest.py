from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from insurance_policy_rag.ingest.corpus_builder import build_corpus


@pytest.fixture(scope="session")
def built(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    """Build the full synthetic corpus once per test session into a temp dir."""
    out = tmp_path_factory.mktemp("corpus")
    entries, truth = build_corpus(out, seed=20261102)
    return out, entries, truth
