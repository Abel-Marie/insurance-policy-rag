"""Deterministic builder for the 35-document synthetic policy corpus.

``python -m insurance_policy_rag.ingest.corpus_builder`` (or ``make data``) renders every
:class:`~insurance_policy_rag.ingest.corpus_model.DocSpec` to ``data/corpus/`` as either a
multi-page PDF (ruled tables drawn as vector graphics, so the parser has to *detect* them) or a
Markdown file with ``<!-- page N -->`` markers, then:

* writes ``data/corpus/ground_truth.json`` — per-document facts with the section path and page
  where each fact was rendered, plus evidence units. Used only by the golden-set builder and the
  graders, never by the retrieval/generation pipeline;
* writes or verifies ``corpus/manifest.yaml`` — document metadata and SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pymupdf
import yaml

from insurance_policy_rag.config import REPO_ROOT, get_settings
from insurance_policy_rag.ingest.corpus_content import build_all_specs, long_date
from insurance_policy_rag.ingest.corpus_model import Anchor, DocSpec, Para, Table

PAGE_W, PAGE_H = 612.0, 792.0
LEFT, RIGHT = 72.0, 540.0
TOP, BOTTOM = 84.0, 726.0
WIDTH = RIGHT - LEFT
BODY_FONT, BODY_SIZE, BODY_LEAD = "helv", 10.0, 13.5
BOLD_FONT = "hebo"
HEAD_SIZES = {1: 13.0, 2: 11.0}
CELL_SIZE, CELL_LEAD, CELL_PAD = 9.0, 11.5, 4.0
MD_LINES_PER_PAGE = 30
MD_CHARS_PER_LINE = 90
FIXED_PDF_DATE = "D:20260501000000Z"


def _wrap(text: str, font: str, size: float, width: float) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}" if cur else w
        if pymupdf.get_text_length(cand, fontname=font, fontsize=size) <= width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


class _PdfLayout:
    """Two-pass layout: collect draw operations per page, then render with page totals."""

    def __init__(self) -> None:
        self.pages: list[list[tuple[Any, ...]]] = [[]]
        self.y = TOP

    @property
    def page_no(self) -> int:
        return len(self.pages)

    def new_page(self) -> None:
        self.pages.append([])
        self.y = TOP

    def ensure(self, height: float) -> None:
        if self.y + height > BOTTOM and self.y > TOP:
            self.new_page()

    def text_lines(self, lines: list[str], font: str, size: float, lead: float) -> None:
        for line in lines:
            self.y += lead
            self.pages[-1].append(("text", LEFT, self.y - (lead - size) / 2, line, font, size))

    @staticmethod
    def table_geometry(table: Table) -> tuple[list[float], list[list[list[str]]], list[float]]:
        ncol = len(table.header)
        natural = []
        for c in range(ncol):
            cells = [table.header[c]] + [r[c] for r in table.rows]
            w = max(
                pymupdf.get_text_length(
                    t, fontname=BOLD_FONT if i == 0 else BODY_FONT, fontsize=CELL_SIZE
                )
                for i, t in enumerate(cells)
            )
            natural.append(w + 2 * CELL_PAD + 2)
        total = sum(natural)
        if total > WIDTH:
            min_w = 70.0
            extra = WIDTH - min_w * ncol
            widths = [min_w + extra * (w - min_w) / (total - min_w * ncol) for w in natural]
            widths = [max(w, min_w) for w in widths]
            scale = WIDTH / sum(widths)
            widths = [w * scale for w in widths]
        else:
            widths = natural
        all_rows = [table.header, *table.rows]
        wrapped = [
            [
                _wrap(cell, BOLD_FONT if r == 0 else BODY_FONT, CELL_SIZE, widths[c] - 2 * CELL_PAD)
                for c, cell in enumerate(row)
            ]
            for r, row in enumerate(all_rows)
        ]
        heights = [max(len(cell) for cell in row) * CELL_LEAD + 2 * CELL_PAD for row in wrapped]
        return widths, wrapped, heights

    @classmethod
    def block_height(cls, block: Para | Table) -> float:
        if isinstance(block, Para):
            return len(_wrap(block.text, BODY_FONT, BODY_SIZE, WIDTH)) * BODY_LEAD + 6
        _, _, heights = cls.table_geometry(block)
        return BODY_LEAD + 3 + sum(heights) + 10

    def table(self, table: Table) -> None:
        widths, wrapped, heights = self.table_geometry(table)
        self.ensure(BODY_LEAD + sum(heights) + 10)
        self.text_lines([table.caption], BOLD_FONT, 9.5, BODY_LEAD)
        self.y += 3
        for r, row in enumerate(wrapped):
            x = LEFT
            for c, cell_lines in enumerate(row):
                rect = (x, self.y, x + widths[c], self.y + heights[r])
                self.pages[-1].append(("rect", rect))
                ty = self.y + CELL_PAD
                for line in cell_lines:
                    ty += CELL_LEAD
                    font = BOLD_FONT if r == 0 else BODY_FONT
                    self.pages[-1].append(("text", x + CELL_PAD, ty - 2.5, line, font, CELL_SIZE))
                x += widths[c]
            self.y += heights[r]
        self.y += 10


def _record(spec: DocSpec, block: Para | Table, section_path: str, page: int) -> None:
    if isinstance(block, Para):
        for key in block.facts:
            spec.facts[key].anchors.append(Anchor(section_path, page, block.text, "paragraph"))
    else:
        for i, keys in block.row_facts.items():
            for key in keys:
                spec.facts[key].anchors.append(
                    Anchor(section_path, page, block.row_text(i), "table_row")
                )


def render_pdf(spec: DocSpec, path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Render ``spec`` to ``path``; return (page count, evidence units)."""
    lay = _PdfLayout()
    units: list[dict[str, Any]] = []
    lay.text_lines(_wrap(spec.title, BOLD_FONT, 18, WIDTH), BOLD_FONT, 18, 24)
    lay.y += 4
    lay.text_lines([f"Issued by {spec.issuer}"], BODY_FONT, 11, 15)
    lay.text_lines(
        [f"Form {spec.form_number} · Effective {long_date(spec.effective_date)}"],
        BODY_FONT,
        BODY_SIZE,
        BODY_LEAD,
    )
    lay.y += 12
    for section in spec.sections:
        path_str = spec.section_path(section)
        size = HEAD_SIZES[section.level]
        head_lines = _wrap(section.heading, BOLD_FONT, size, WIDTH)
        first = _PdfLayout.block_height(section.blocks[0]) if section.blocks else 0.0
        lay.ensure(len(head_lines) * (size + 5) + 10 + min(first, 0.6 * (BOTTOM - TOP)))
        lay.y += 8
        lay.text_lines(head_lines, BOLD_FONT, size, size + 5)
        lay.y += 2
        for block in section.blocks:
            if isinstance(block, Para):
                lines = _wrap(block.text, BODY_FONT, BODY_SIZE, WIDTH)
                lay.ensure(len(lines) * BODY_LEAD + 6)
                page = lay.page_no
                lay.text_lines(lines, BODY_FONT, BODY_SIZE, BODY_LEAD)
                lay.y += 6
                units.append(
                    {
                        "section_path": path_str,
                        "page": page,
                        "kind": "paragraph",
                        "text": block.text,
                    }
                )
            else:
                lay.table(block)
                page = lay.page_no
                for i in range(len(block.rows)):
                    units.append(
                        {
                            "section_path": path_str,
                            "page": page,
                            "kind": "table_row",
                            "text": block.row_text(i),
                        }
                    )
            _record(spec, block, path_str, page)

    doc = pymupdf.open()
    n_pages = len(lay.pages)
    for i, ops in enumerate(lay.pages, start=1):
        pdf_page = doc.new_page(width=PAGE_W, height=PAGE_H)
        pdf_page.insert_text(
            (LEFT, 52), f"{spec.issuer} | {spec.title}", fontname=BODY_FONT, fontsize=8
        )
        pdf_page.insert_text(
            (LEFT, 760),
            f"Form {spec.form_number} | Page {i} of {n_pages}",
            fontname=BODY_FONT,
            fontsize=8,
        )
        for op in ops:
            if op[0] == "text":
                _, x, y, text, font, size = op
                pdf_page.insert_text((x, y), text, fontname=font, fontsize=size)
            else:
                pdf_page.draw_rect(pymupdf.Rect(*op[1]), color=(0, 0, 0), width=0.6)
    doc.set_metadata(
        {
            "title": spec.title,
            "author": spec.issuer,
            "subject": f"Synthetic {spec.doc_type} ({spec.form_number})",
            "creator": "insurance-policy-rag corpus builder",
            "producer": "insurance-policy-rag corpus builder",
            "creationDate": FIXED_PDF_DATE,
            "modDate": FIXED_PDF_DATE,
            "keywords": "synthetic",
        }
    )
    doc.save(path, garbage=4, deflate=True, no_new_id=True)
    doc.close()
    return n_pages, units


def _md_table(table: Table) -> list[str]:
    lines = ["| " + " | ".join(table.header) + " |", "|" + "---|" * len(table.header)]
    lines += ["| " + " | ".join(r) + " |" for r in table.rows]
    return lines


def render_markdown(spec: DocSpec, path: Path) -> tuple[int, list[dict[str, Any]]]:
    front = {
        "doc_id": spec.doc_id,
        "title": spec.title,
        "issuer": spec.issuer,
        "form_number": spec.form_number,
        "effective_date": spec.effective_date,
        "document_type": spec.doc_type,
    }
    out = ["---", yaml.safe_dump(front, sort_keys=False).strip(), "---", "", "<!-- page 1 -->"]
    out += [f"# {spec.title}", ""]
    out += [
        f"Issued by {spec.issuer} · Form {spec.form_number} · Effective "
        f"{long_date(spec.effective_date)}",
        "",
    ]
    page, used = 1, 6
    units: list[dict[str, Any]] = []

    def need(n: int) -> None:
        nonlocal page, used
        if used + n > MD_LINES_PER_PAGE:
            page += 1
            used = 0
            out.extend([f"<!-- page {page} -->", ""])
        used += n

    for section in spec.sections:
        path_str = spec.section_path(section)
        need(2 + 3)
        used -= 3
        out += ["#" * (section.level + 1) + f" {section.heading}", ""]
        for block in section.blocks:
            if isinstance(block, Para):
                need(math.ceil(len(block.text) / MD_CHARS_PER_LINE) + 1)
                out += [block.text, ""]
                units.append(
                    {
                        "section_path": path_str,
                        "page": page,
                        "kind": "paragraph",
                        "text": block.text,
                    }
                )
            else:
                need(len(block.rows) + 5)
                out += [f"**{block.caption}**", "", *_md_table(block), ""]
                for i in range(len(block.rows)):
                    units.append(
                        {
                            "section_path": path_str,
                            "page": page,
                            "kind": "table_row",
                            "text": block.row_text(i),
                        }
                    )
            _record(spec, block, path_str, page)
    path.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8", newline="\n")
    return page, units


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def build_corpus(out_dir: Path, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Render all documents; return (manifest entries, ground truth)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    truth: dict[str, Any] = {}
    for spec in build_all_specs(seed):
        ext = "pdf" if spec.fmt == "pdf" else "md"
        path = out_dir / f"{spec.doc_id}.{ext}"
        render = render_pdf if spec.fmt == "pdf" else render_markdown
        n_pages, units = render(spec, path)
        missing = [k for k, f in spec.facts.items() if not f.anchors]
        if missing:
            raise AssertionError(f"{spec.doc_id}: facts never rendered: {missing}")
        entries.append(
            {
                "doc_id": spec.doc_id,
                "title": spec.title,
                "insurer_or_source": spec.issuer,
                "product": spec.product,
                "aliases": spec.aliases,
                "jurisdiction": spec.jurisdiction,
                "form_number": spec.form_number,
                "effective_date": spec.effective_date,
                "document_type": spec.doc_type,
                "family": spec.family,
                "format": ext,
                "path": f"data/corpus/{path.name}",
                "pages": n_pages,
                "url": f"synthetic://insurance-policy-rag/{spec.doc_id}",
                "sha256": sha256(path),
            }
        )
        truth[spec.doc_id] = {
            "title": spec.title,
            "issuer": spec.issuer,
            "product": spec.product,
            "aliases": spec.aliases,
            "jurisdiction": spec.jurisdiction,
            "family": spec.family,
            "doc_type": spec.doc_type,
            "form_number": spec.form_number,
            "features": sorted(spec.features),
            "params": spec.params,
            "units": units,
            "facts": {k: asdict(f) for k, f in spec.facts.items()},
        }
    serialized = json.dumps(truth, indent=1, sort_keys=True)
    (out_dir / "ground_truth.json").write_text(serialized, encoding="utf-8", newline="\n")
    # Return exactly what consumers read back from disk (sorted keys, JSON types).
    return entries, json.loads(serialized)


def manifest_document(entries: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    return {
        "corpus": "insurance-policy-rag synthetic policy corpus",
        "synthetic": True,
        "note": (
            "All insurers, products, regulators and jurisdictions are invented. Documents imitate "
            "the structure of SEC Form N-4/N-6 prospectuses, specimen contracts, NAIC-style "
            "buyer's guides and state replacement regulations; no text is copied from real "
            "filings. Regenerate with `make data`."
        ),
        "generator": "insurance_policy_rag.ingest.corpus_builder",
        "seed": seed,
        "documents": entries,
    }


def verify_against_manifest(entries: list[dict[str, Any]], manifest_path: Path) -> list[str]:
    """Return a list of mismatch descriptions (empty when the corpus matches the manifest)."""
    if not manifest_path.exists():
        return [f"{manifest_path} does not exist"]
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    expected = {d["doc_id"]: d["sha256"] for d in manifest["documents"]}
    got = {e["doc_id"]: e["sha256"] for e in entries}
    problems = [f"missing from build: {d}" for d in sorted(set(expected) - set(got))]
    problems += [f"not in manifest: {d}" for d in sorted(set(got) - set(expected))]
    problems += [
        f"checksum mismatch: {d}" for d in sorted(set(got) & set(expected)) if got[d] != expected[d]
    ]
    return problems


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=settings.corpus_dir)
    parser.add_argument("--seed", type=int, default=settings.seed)
    parser.add_argument("--manifest", type=Path, default=settings.corpus_manifest)
    parser.add_argument(
        "--write-manifest", action="store_true", help="overwrite the manifest instead of checking"
    )
    args = parser.parse_args(argv)
    entries, _ = build_corpus(args.out, args.seed)
    print(
        f"built {len(entries)} documents ({sum(e['pages'] for e in entries)} pages) in {args.out}"
    )
    if args.write_manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            yaml.safe_dump(manifest_document(entries, args.seed), sort_keys=False, width=100),
            encoding="utf-8",
            newline="\n",
        )
        print(f"wrote {args.manifest.relative_to(REPO_ROOT)}")
        return 0
    problems = verify_against_manifest(entries, args.manifest)
    for p in problems:
        print(f"MANIFEST: {p}", file=sys.stderr)
    if not problems:
        print("all checksums match corpus/manifest.yaml")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
