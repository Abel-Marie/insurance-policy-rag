"""Section-aware parent-child chunking (ADR 0001) and the naive fixed-size ablation baseline."""

from __future__ import annotations

from collections.abc import Iterable

from insurance_policy_rag.models import Chunk, Parent, ParsedDocument, Segment
from insurance_policy_rag.text import word_count


def _header(doc: ParsedDocument, section_path: str) -> str:
    return f"{doc.title} | {section_path}"


def section_chunks(
    doc: ParsedDocument, target_words: int = 90
) -> tuple[list[Chunk], dict[str, Parent]]:
    """Children never cross a section boundary; each table is exactly one child (with caption).
    Parents are whole sections."""
    chunks: list[Chunk] = []
    parents: dict[str, Parent] = {}
    # Group content blocks by section, preserving order.
    sections: dict[str, list[Segment]] = {}
    for b in doc.blocks:
        if b.kind == "heading":
            sections.setdefault(b.section_path, [])
            continue
        kind = "table" if b.kind == "table" else "paragraph"
        sections.setdefault(b.section_path, []).append(
            Segment(kind, b.text, b.page, b.section_path, b.caption)
        )
    for p_idx, (path, segments) in enumerate(sections.items()):
        if not segments:
            continue
        parent_id = f"{doc.doc_id}::s{p_idx:03d}"
        parents[parent_id] = Parent(
            parent_id, doc.doc_id, doc.title, doc.form_number, path, segments
        )
        buf: list[Segment] = []

        def emit(segs: list[Segment], kind: str, parent_id: str = parent_id) -> None:
            text = "\n\n".join(f"{s.caption}\n{s.text}" if s.caption else s.text for s in segs)
            pages = sorted({s.page for s in segs})
            cid = f"{doc.doc_id}::c{len(chunks):04d}"
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=doc.doc_id,
                    parent_id=parent_id,
                    kind=kind,
                    text=text,
                    index_text=f"{_header(doc, segs[0].section_path)}\n{text}",
                    section_path=segs[0].section_path,
                    page=segs[0].page,
                    pages=pages,
                    title=doc.title,
                    form_number=doc.form_number,
                )
            )

        for seg in segments:
            if seg.kind == "table":
                if buf:
                    emit(buf, "text")
                    buf = []
                emit([seg], "table")
                continue
            if buf and sum(word_count(s.text) for s in buf) + word_count(seg.text) > target_words:
                emit(buf, "text")
                buf = []
            buf.append(seg)
        if buf:
            emit(buf, "text")
    return chunks, parents


def _linearize(doc: ParsedDocument) -> Iterable[tuple[str, int]]:
    """Yield (line, page) for the whole document in reading order, tables as Markdown lines."""
    for b in doc.blocks:
        if b.kind == "table":
            if b.caption:
                yield b.caption, b.page
            for line in b.text.splitlines():
                yield line, b.page
        else:
            yield b.text, b.page


def naive_chunks(
    doc: ParsedDocument, window_words: int = 90, overlap_words: int = 15
) -> tuple[list[Chunk], dict[str, Parent]]:
    """Fixed word windows over the linearised document, ignoring structure (ablation baseline).

    Line breaks are preserved inside a window so Markdown table rows stay readable, but windows
    cut through tables and sections. Each window is its own parent; the only metadata attached is
    the document title (no section path)."""
    words: list[tuple[str, int, bool]] = []  # (word, page, ends_line)
    for line, page in _linearize(doc):
        toks = line.split()
        for i, tok in enumerate(toks):
            words.append((tok, page, i == len(toks) - 1))
    chunks: list[Chunk] = []
    parents: dict[str, Parent] = {}
    step = max(1, window_words - overlap_words)
    for start in range(0, max(1, len(words) - overlap_words), step):
        window = words[start : start + window_words]
        if not window:
            break
        lines: list[str] = []
        cur: list[str] = []
        for tok, _, ends in window:
            cur.append(tok)
            if ends:
                lines.append(" ".join(cur))
                cur = []
        if cur:
            lines.append(" ".join(cur))
        text = "\n".join(lines)
        pages = sorted({p for _, p, _ in window})
        cid = f"{doc.doc_id}::w{len(chunks):04d}"
        parents[cid] = Parent(
            cid, doc.doc_id, doc.title, doc.form_number, "", [Segment("window", text, pages[0], "")]
        )
        chunks.append(
            Chunk(
                chunk_id=cid,
                doc_id=doc.doc_id,
                parent_id=cid,
                kind="window",
                text=text,
                index_text=f"{doc.title}\n{text}",
                section_path="",
                page=pages[0],
                pages=pages,
                title=doc.title,
                form_number=doc.form_number,
            )
        )
    return chunks, parents


def chunk_corpus(
    docs: list[ParsedDocument],
    strategy: str = "section",
    target_words: int = 90,
    window_words: int = 90,
    overlap_words: int = 15,
) -> tuple[list[Chunk], dict[str, Parent]]:
    all_chunks: list[Chunk] = []
    all_parents: dict[str, Parent] = {}
    for doc in docs:
        if strategy == "section":
            c, p = section_chunks(doc, target_words)
        elif strategy == "naive":
            c, p = naive_chunks(doc, window_words, overlap_words)
        else:
            raise ValueError(f"unknown chunking strategy {strategy!r}")
        all_chunks += c
        all_parents.update(p)
    return all_chunks, all_parents
