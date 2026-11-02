"""Document model used by the synthetic corpus builder.

A :class:`DocSpec` is a format-independent description of one policy document: numbered
sections containing paragraphs and tables, plus a registry of *facts* (the ground truth
behind the golden question set). Renderers turn a spec into a PDF or Markdown file and record,
for every fact, the section path and page number where its evidence was rendered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Para:
    text: str
    facts: tuple[str, ...] = ()


@dataclass
class Table:
    caption: str
    header: list[str]
    rows: list[list[str]]
    row_facts: dict[int, tuple[str, ...]] = field(default_factory=dict)

    def row_text(self, i: int) -> str:
        """Plain-text rendering of one row with its header (used as fact evidence)."""
        cells = [f"{h}: {c}" for h, c in zip(self.header, self.rows[i], strict=True)]
        return f"{self.caption} — " + "; ".join(cells)


Block = Para | Table


@dataclass
class Section:
    number: str
    title: str
    heading: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def level(self) -> int:
        return self.number.count(".") + 1


@dataclass
class Anchor:
    section_path: str
    page: int
    evidence: str
    kind: str  # "paragraph" | "table_row"


@dataclass
class Fact:
    key: str
    attribute: str
    value: str
    unit: str
    number: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    anchors: list[Anchor] = field(default_factory=list)


@dataclass
class DocSpec:
    doc_id: str
    title: str
    issuer: str
    form_number: str
    effective_date: str
    doc_type: str
    family: str
    fmt: str  # "pdf" | "md"
    product: str | None = None
    aliases: list[str] = field(default_factory=list)
    jurisdiction: str | None = None
    features: set[str] = field(default_factory=set)
    sections: list[Section] = field(default_factory=list)
    facts: dict[str, Fact] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def section_path(self, section: Section) -> str:
        parts = []
        number = section.number
        by_number = {s.number: s for s in self.sections}
        while True:
            parts.append(by_number[number].heading)
            if "." not in number:
                break
            number = number.rsplit(".", 1)[0]
        return " > ".join(reversed(parts))


class DocBuilder:
    """Small DSL for writing numbered sections, paragraphs, tables and facts."""

    def __init__(self, spec: DocSpec, l1_format: str = "{n}. {title}") -> None:
        self.spec = spec
        self._l1 = 0
        self._l2 = 0
        self._current: Section | None = None
        self._l1_format = l1_format

    def h1(self, title: str) -> None:
        self._l1 += 1
        self._l2 = 0
        number = str(self._l1)
        heading = self._l1_format.format(n=number, title=title)
        self._current = Section(number, title, heading)
        self.spec.sections.append(self._current)

    def h2(self, title: str) -> None:
        self._l2 += 1
        number = f"{self._l1}.{self._l2}"
        self._current = Section(number, title, f"{number} {title}")
        self.spec.sections.append(self._current)

    def p(self, text: str, *facts: str) -> None:
        assert self._current is not None, "paragraph before first heading"
        for f in facts:
            assert f in self.spec.facts, f"unknown fact {f}"
        self._current.blocks.append(Para(" ".join(text.split()), tuple(facts)))

    def table(
        self,
        caption: str,
        header: list[str],
        rows: list[list[str]],
        row_facts: dict[int, tuple[str, ...]] | None = None,
    ) -> None:
        assert self._current is not None, "table before first heading"
        for keys in (row_facts or {}).values():
            for f in keys:
                assert f in self.spec.facts, f"unknown fact {f}"
        self._current.blocks.append(Table(caption, header, rows, dict(row_facts or {})))

    def fact(
        self,
        key: str,
        attribute: str,
        value: str,
        unit: str,
        number: float | None = None,
        **extra: Any,
    ) -> str:
        assert key not in self.spec.facts, f"duplicate fact {key}"
        self.spec.facts[key] = Fact(key, attribute, value, unit, number, dict(extra))
        return key
