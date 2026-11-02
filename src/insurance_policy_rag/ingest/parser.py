"""Parse policy PDFs and Markdown files into blocks with page numbers and section paths.

PDFs are read with PyMuPDF: tables are *detected* with ``Page.find_tables()`` (ruled-line
strategy) and converted to Markdown; text lines inside table areas are dropped so table content is
not duplicated; headings are recognised by bold font and size; running headers/footers are
removed, and the form number is read from the footer. Markdown files use front matter for
metadata, ``#``/``##``/``###`` for title and headings, and ``<!-- page N -->`` page markers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import yaml

from insurance_policy_rag.models import FRONT_MATTER, Block, ParsedDocument

if hasattr(pymupdf, "no_recommend_layout"):
    pymupdf.no_recommend_layout()  # the optional layout add-on is not needed for ruled tables

HEADER_MAX_Y = 60.0
FOOTER_MIN_Y = 745.0
TITLE_MIN_SIZE = 16.0
HEADING_MIN_SIZE = 10.5
H1_MIN_SIZE = 12.5
PARAGRAPH_GAP = 3.0
_FOOTER = re.compile(r"Form\s+(\S+)\s+\|\s+Page\s+(\d+)\s+of\s+(\d+)")
_PAGE_MARKER = re.compile(r"<!--\s*page\s+(\d+)\s*-->")


@dataclass
class _Line:
    y0: float
    y1: float
    text: str
    size: float
    bold: bool


def table_to_markdown(rows: list[list[str]]) -> str:
    header, *body = rows
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _clean_cell(cell: Any) -> str:
    return " ".join(str(cell or "").split())


class _SectionTracker:
    def __init__(self) -> None:
        self.stack: list[str] = []

    def push(self, heading: str, level: int) -> None:
        self.stack = [*self.stack[: level - 1], heading]

    @property
    def path(self) -> str:
        return " > ".join(self.stack) if self.stack else FRONT_MATTER


def _page_lines(page: pymupdf.Page, exclude: list[pymupdf.Rect]) -> tuple[list[_Line], str]:
    lines: list[_Line] = []
    footer = ""
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = line["spans"]
            text = "".join(s["text"] for s in spans).strip()
            if not text:
                continue
            x0, y0, x1, y1 = line["bbox"]
            if y1 < HEADER_MAX_Y:
                continue
            if y0 > FOOTER_MIN_Y:
                footer = text
                continue
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if any(r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1 for r in exclude):
                continue
            size = max(s["size"] for s in spans)
            bold = any("Bold" in s["font"] or s["flags"] & 16 for s in spans)
            lines.append(_Line(y0, y1, text, size, bold))
    lines.sort(key=lambda ln: ln.y0)
    return lines, footer


def parse_pdf(path: Path, doc_id: str | None = None) -> ParsedDocument:
    doc_id = doc_id or path.stem
    blocks: list[Block] = []
    tracker = _SectionTracker()
    title_parts: list[str] = []
    form_number = ""
    with pymupdf.open(path) as pdf:
        page_count = pdf.page_count
        for page_no, page in enumerate(pdf, start=1):
            tables = page.find_tables().tables
            rects = [pymupdf.Rect(t.bbox) for t in tables]
            lines, footer = _page_lines(page, rects)
            if m := _FOOTER.search(footer):
                form_number = m.group(1)
            # Merge text lines and tables into one y-ordered stream.
            items: list[tuple[float, Any]] = [(ln.y0, ln) for ln in lines]
            items += [(r.y0, t) for r, t in zip(rects, tables, strict=True)]
            items.sort(key=lambda it: it[0])
            para: list[str] = []
            last_y1 = -1e9
            pending_caption = ""

            def flush(page_no: int = page_no) -> None:
                nonlocal para
                if para:
                    text = " ".join(para)
                    blocks.append(Block("paragraph", text, page_no, tracker.path))
                    para = []

            heading_buf: list[_Line] = []

            def flush_heading(page_no: int = page_no) -> None:
                nonlocal heading_buf
                if heading_buf:
                    text = " ".join(h.text for h in heading_buf)
                    level = 1 if heading_buf[0].size >= H1_MIN_SIZE else 2
                    tracker.push(text, level)
                    blocks.append(Block("heading", text, page_no, tracker.path, level=level))
                    heading_buf = []

            for _, item in items:
                if isinstance(item, _Line):
                    ln = item
                    if ln.size >= TITLE_MIN_SIZE and page_no == 1:
                        title_parts.append(ln.text)
                        continue
                    if ln.bold and ln.size >= HEADING_MIN_SIZE:
                        flush()
                        if heading_buf and abs(heading_buf[-1].size - ln.size) > 0.1:
                            flush_heading()
                        heading_buf.append(ln)
                        last_y1 = ln.y1
                        continue
                    flush_heading()
                    if ln.bold and ln.text.startswith("Table "):
                        flush()
                        pending_caption = ln.text
                        last_y1 = ln.y1
                        continue
                    if para and ln.y0 - last_y1 > PARAGRAPH_GAP:
                        flush()
                    para.append(ln.text)
                    last_y1 = ln.y1
                else:
                    flush_heading()
                    flush()
                    rows = [[_clean_cell(c) for c in row] for row in item.extract()]
                    rows = [r for r in rows if any(r)]
                    if len(rows) >= 2:
                        blocks.append(
                            Block(
                                "table",
                                table_to_markdown(rows),
                                page_no,
                                tracker.path,
                                caption=pending_caption,
                            )
                        )
                    pending_caption = ""
                    last_y1 = item.bbox[3]
            flush_heading()
            flush()
    return ParsedDocument(
        doc_id=doc_id,
        title=" ".join(title_parts),
        form_number=form_number,
        fmt="pdf",
        page_count=page_count,
        blocks=blocks,
    )


def parse_markdown(path: Path, doc_id: str | None = None) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    if raw.startswith("---"):
        _, fm, raw = raw.split("---", 2)
        meta = yaml.safe_load(fm) or {}
    doc_id = doc_id or meta.get("doc_id") or path.stem
    blocks: list[Block] = []
    tracker = _SectionTracker()
    title = str(meta.get("title", ""))
    page = 1
    para: list[str] = []
    table: list[str] = []
    caption = ""

    def flush() -> None:
        nonlocal para, table, caption
        if para:
            blocks.append(Block("paragraph", " ".join(para), page, tracker.path))
            para = []
        if table:
            blocks.append(Block("table", "\n".join(table), page, tracker.path, caption=caption))
            table = []
            caption = ""

    for line in raw.splitlines():
        stripped = line.strip()
        if m := _PAGE_MARKER.fullmatch(stripped):
            flush()
            page = int(m.group(1))
            continue
        if not stripped:
            flush()
            continue
        if stripped.startswith("#"):
            flush()
            hashes = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[hashes:].strip()
            if hashes == 1:
                title = title or text
                continue
            level = hashes - 1
            tracker.push(text, level)
            blocks.append(Block("heading", text, page, tracker.path, level=level))
            continue
        if stripped.startswith("|"):
            if para:
                blocks.append(Block("paragraph", " ".join(para), page, tracker.path))
                para = []
            table.append(stripped)
            continue
        if stripped.startswith("**Table") and stripped.endswith("**"):
            flush()
            caption = stripped.strip("*")
            continue
        para.append(stripped)
    flush()
    return ParsedDocument(
        doc_id=str(doc_id),
        title=title,
        form_number=str(meta.get("form_number", "")),
        fmt="md",
        page_count=page,
        blocks=blocks,
        metadata=meta,
    )


def parse_document(path: Path, doc_id: str | None = None) -> ParsedDocument:
    if path.suffix.lower() == ".pdf":
        return parse_pdf(path, doc_id)
    return parse_markdown(path, doc_id)


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))[
        "documents"
    ]
    return docs


def parse_corpus(corpus_dir: Path, manifest: list[dict[str, Any]]) -> list[ParsedDocument]:
    """Parse every manifest document found in ``corpus_dir`` (manifest metadata wins for IDs)."""
    parsed = []
    for entry in manifest:
        path = corpus_dir / Path(entry["path"]).name
        doc = parse_document(path, entry["doc_id"])
        doc.metadata = {**doc.metadata, **entry}
        if not doc.form_number:
            doc.form_number = entry["form_number"]
        parsed.append(doc)
    return parsed


def parse_markdown_table(text: str) -> tuple[list[str], list[list[str]]]:
    """Split a Markdown table into (header, rows). Rows without a header row are returned with an
    empty header (this happens for tables cut in half by naive chunking)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|")]
    cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines]
    sep_idx = next(
        (i for i, row in enumerate(cells) if row and all(set(c) <= {"-", ":"} for c in row)),
        None,
    )
    if sep_idx is None:
        return [], [r for r in cells if any(r)]
    header = cells[sep_idx - 1] if sep_idx >= 1 else []
    return header, [r for r in cells[sep_idx + 1 :] if any(r)]
