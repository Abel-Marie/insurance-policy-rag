"""Rendering helpers for the citation inspector (pure functions, unit-tested; no Streamlit)."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pymupdf

from insurance_policy_rag.generate.schema import Citation


def citation_label(c: Citation) -> str:
    section = c.section_path.split(" > ")[-1]
    return f"{c.doc_id} · form {c.form_number} · p. {c.page} · {section}"


def _search_terms(quote: str) -> list[str]:
    """Strings to look for on a PDF page: a table row is searched cell by cell."""
    if quote.strip().startswith("|"):
        return [c.strip() for c in quote.strip().strip("|").split("|") if c.strip()]
    return [quote.strip()]


def pdf_page_png(pdf_path: Path, page: int, quote: str = "", zoom: float = 1.5) -> bytes:
    """PNG of one PDF page with the cited quote highlighted (in-memory; the file is untouched)."""
    with pymupdf.open(pdf_path) as doc:
        tmp = pymupdf.open()
        tmp.insert_pdf(doc, from_page=page - 1, to_page=page - 1)
        pg = tmp[0]
        for term in _search_terms(quote):
            for rect in pg.search_for(term)[:3]:
                annot = pg.add_highlight_annot(rect)
                annot.update()
        png: bytes = pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
        tmp.close()
    return png


def highlight_html(text: str, quote: str) -> str:
    """HTML-escaped ``text`` with the first occurrence of ``quote`` wrapped in <mark>."""
    escaped = html.escape(text)
    q = html.escape(quote.strip())
    if q and q in escaped:
        return escaped.replace(q, f"<mark>{q}</mark>", 1)
    for term in _search_terms(quote):
        t = html.escape(term)
        if t:
            escaped = re.sub(re.escape(t), f"<mark>{t}</mark>", escaped, count=1)
    return escaped
