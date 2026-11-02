"""Split parent sections into citable evidence units (sentences and table rows)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from insurance_policy_rag.generate.schema import Citation
from insurance_policy_rag.ingest.parser import parse_markdown_table
from insurance_policy_rag.models import Parent
from insurance_policy_rag.text import split_sentences

_CAPTION_PREFIX = re.compile(r"^Table\s+[A-Z0-9-]+\.\s*")


@dataclass
class EvidenceUnit:
    text: str  # verbatim span (a sentence or one Markdown row line)
    rendered: str  # rows: "Header value; Header value"; sentences: same as text
    kind: str  # "sentence" | "row"
    doc_id: str
    form_number: str
    page: int
    section_path: str
    parent_id: str
    caption: str = ""
    header: list[str] = field(default_factory=list)
    cells: list[str] = field(default_factory=list)
    span_start: int = 0
    span_end: int = 0
    rank: int = 0

    def citation(self) -> Citation:
        return Citation(
            doc_id=self.doc_id,
            form_number=self.form_number,
            page=self.page,
            section_path=self.section_path,
            chunk_id=self.parent_id,
            quote_span=self.text,
            span_start=self.span_start,
            span_end=self.span_end,
        )

    @property
    def table_name(self) -> str:
        name = _CAPTION_PREFIX.sub("", self.caption).strip()
        if name:
            return name
        last = self.section_path.split(" > ")[-1]
        return re.sub(r"^(?:Section|Part)?\s*[\d.]+\s*", "", last).strip() or "Table"


def render_row(header: list[str], cells: list[str]) -> str:
    if header and len(header) == len(cells):
        return "; ".join(f"{h} {c}" for h, c in zip(header, cells, strict=True))
    return " ".join(cells)


def units_from_parent(parent: Parent, rank: int = 0) -> list[EvidenceUnit]:
    full = parent.text
    cursor = 0
    units: list[EvidenceUnit] = []

    def locate(span: str) -> tuple[int, int]:
        nonlocal cursor
        start = full.find(span, cursor)
        if start < 0:
            start = full.find(span)
        if start < 0:
            return 0, 0
        cursor = start + len(span)
        return start, start + len(span)

    def base(page: int, section_path: str) -> dict[str, object]:
        return {
            "doc_id": parent.doc_id,
            "form_number": parent.form_number,
            "page": page,
            "section_path": section_path or parent.section_path,
            "parent_id": parent.parent_id,
            "rank": rank,
        }

    for seg in parent.segments:
        lines = seg.text.splitlines() if seg.kind != "paragraph" else [seg.text]
        caption = seg.caption
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith("|"):
                block = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    block.append(lines[i].strip())
                    i += 1
                header, rows = parse_markdown_table("\n".join(block))
                row_lines = [
                    ln for ln in block if not set(ln.replace("|", "").strip()) <= {"-", ":", " "}
                ]
                if header:
                    row_lines = row_lines[1:]
                for raw, cells in zip(row_lines, rows, strict=False):
                    start, end = locate(raw)
                    units.append(
                        EvidenceUnit(
                            text=raw,
                            rendered=render_row(header, cells),
                            kind="row",
                            caption=caption,
                            header=header,
                            cells=cells,
                            span_start=start,
                            span_end=end,
                            **base(seg.page, seg.section_path),  # type: ignore[arg-type]
                        )
                    )
                caption = ""
                continue
            if line.startswith("Table ") and i + 1 < len(lines) and lines[i + 1].startswith("|"):
                caption = line
                i += 1
                continue
            for sent in split_sentences(line):
                start, end = locate(sent)
                units.append(
                    EvidenceUnit(
                        text=sent,
                        rendered=sent,
                        kind="sentence",
                        span_start=start,
                        span_end=end,
                        **base(seg.page, seg.section_path),  # type: ignore[arg-type]
                    )
                )
            i += 1
    return units
