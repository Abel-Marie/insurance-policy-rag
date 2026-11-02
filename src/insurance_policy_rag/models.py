"""Core data structures shared by ingestion, indexing, retrieval and generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FRONT_MATTER = "Front Matter"


@dataclass
class Block:
    """One parsed unit of a document."""

    kind: str  # "heading" | "paragraph" | "table"
    text: str  # for tables: Markdown (header, separator, rows)
    page: int
    section_path: str
    level: int = 0
    caption: str = ""


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    form_number: str
    fmt: str
    page_count: int
    blocks: list[Block]
    metadata: dict[str, Any] = field(default_factory=dict)

    def section_paths(self) -> list[str]:
        seen: dict[str, None] = {}
        for b in self.blocks:
            seen.setdefault(b.section_path, None)
        return list(seen)


@dataclass
class Segment:
    """A piece of parent text with its own page (used for evidence units and citations)."""

    kind: str  # "paragraph" | "table" | "window"
    text: str
    page: int
    section_path: str
    caption: str = ""


@dataclass
class Parent:
    parent_id: str
    doc_id: str
    title: str
    form_number: str
    section_path: str
    segments: list[Segment]

    @property
    def text(self) -> str:
        return "\n\n".join(
            (f"{s.caption}\n{s.text}" if s.caption else s.text) for s in self.segments
        )


@dataclass
class Chunk:
    """A retrieval unit (child chunk)."""

    chunk_id: str
    doc_id: str
    parent_id: str
    kind: str  # "text" | "table" | "window"
    text: str
    index_text: str
    section_path: str
    page: int
    pages: list[int]
    title: str
    form_number: str


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    rank: int = 0
    features: dict[str, float] = field(default_factory=dict)
