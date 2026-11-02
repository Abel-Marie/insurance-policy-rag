from __future__ import annotations

from pathlib import Path
from typing import Any

from insurance_policy_rag.ingest.parser import parse_markdown_table, table_to_markdown
from insurance_policy_rag.models import ParsedDocument

Built = tuple[Path, list[dict[str, Any]], dict[str, Any]]


def _row_values(unit_text: str) -> list[str]:
    cells = unit_text.split(" — ", 1)[1].split("; ")
    return [c.split(": ", 1)[1] for c in cells]


def test_parser_recovers_every_ground_truth_unit(
    built: Built, parsed: list[ParsedDocument]
) -> None:
    """Every paragraph and table row the builder rendered is recovered on the same page and under
    the same section path — for PDFs this means tables were detected from vector graphics."""
    _, _, truth = built
    missing = []
    for doc in parsed:
        for unit in truth[doc.doc_id]["units"]:
            candidates = [
                b
                for b in doc.blocks
                if b.page == unit["page"] and b.section_path == unit["section_path"]
            ]
            if unit["kind"] == "paragraph":
                ok = any(b.kind == "paragraph" and unit["text"] in b.text for b in candidates)
            else:
                values = _row_values(unit["text"])
                ok = any(
                    b.kind == "table" and values in parse_markdown_table(b.text)[1]
                    for b in candidates
                )
            if not ok:
                missing.append((doc.doc_id, unit["kind"], unit["page"], unit["text"][:60]))
    assert missing == []


def test_pdf_metadata_from_title_and_footer(built: Built, parsed: list[ParsedDocument]) -> None:
    _, _, truth = built
    for doc in parsed:
        assert doc.title == truth[doc.doc_id]["title"]
        assert doc.form_number == truth[doc.doc_id]["form_number"]
    pdfs = [d for d in parsed if d.fmt == "pdf"]
    assert len(pdfs) == 25
    assert all(any(b.kind == "table" for b in d.blocks) for d in pdfs)


def test_running_headers_and_footers_are_removed(parsed: list[ParsedDocument]) -> None:
    for doc in parsed:
        for b in doc.blocks:
            assert "| Page " not in b.text
            assert not b.text.startswith(doc.metadata["insurer_or_source"] + " | ")


def test_table_captions_attached(parsed: list[ParsedDocument]) -> None:
    horizon = next(d for d in parsed if d.doc_id == "aur-va-horizon")
    tables = [b for b in horizon.blocks if b.kind == "table"]
    captions = [t.caption for t in tables]
    assert "Table 2. Surrender Charge Schedule" in captions
    sc = tables[captions.index("Table 2. Surrender Charge Schedule")]
    header, rows = parse_markdown_table(sc.text)
    assert header == ["Contract Year", "Surrender Charge"]
    assert rows[2] == ["3", "6%"]
    assert sc.section_path.endswith("Surrender Charge")


def test_markdown_table_helpers_roundtrip() -> None:
    rows = [["Year", "Charge"], ["1", "7%"], ["2", "6%"]]
    header, body = parse_markdown_table(table_to_markdown(rows))
    assert header == rows[0]
    assert body == rows[1:]
    # A fragment without header/separator (as produced by naive windows) still yields rows.
    assert parse_markdown_table("| 2 | 6% |\n| 3 | 5% |") == ([], [["2", "6%"], ["3", "5%"]])
