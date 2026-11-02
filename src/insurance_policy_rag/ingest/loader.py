"""Load the parsed corpus, caching parser output keyed by the manifest checksum."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

from insurance_policy_rag.config import Settings, get_settings
from insurance_policy_rag.ingest.parser import load_manifest, parse_corpus
from insurance_policy_rag.models import ParsedDocument

PARSER_CACHE_VERSION = "1"


def _cache_key(manifest_path: Path) -> str:
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:16]
    return f"parsed-v{PARSER_CACHE_VERSION}-{digest}.pkl"


def ensure_corpus(settings: Settings) -> None:
    """Build the corpus if it is missing (first run on a clean checkout)."""
    if not (settings.corpus_dir / "ground_truth.json").exists():
        from insurance_policy_rag.ingest.corpus_builder import build_corpus

        build_corpus(settings.corpus_dir, settings.seed)


def load_parsed_corpus(
    settings: Settings | None = None, use_cache: bool = True
) -> tuple[list[ParsedDocument], list[dict[str, Any]]]:
    settings = settings or get_settings()
    ensure_corpus(settings)
    manifest = load_manifest(settings.corpus_manifest)
    cache = settings.data_dir / "index" / _cache_key(settings.corpus_manifest)
    if use_cache and cache.exists():
        with cache.open("rb") as fh:
            docs: list[ParsedDocument] = pickle.load(fh)
        return docs, manifest
    docs = parse_corpus(settings.corpus_dir, manifest)
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("wb") as fh:
            pickle.dump(docs, fh)
    return docs, manifest
