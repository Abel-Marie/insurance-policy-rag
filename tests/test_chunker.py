from __future__ import annotations

from insurance_policy_rag.ingest.chunker import chunk_corpus, naive_chunks, section_chunks
from insurance_policy_rag.ingest.parser import parse_markdown_table
from insurance_policy_rag.models import ParsedDocument
from insurance_policy_rag.text import word_count


def test_section_children_stay_inside_one_section(parsed: list[ParsedDocument]) -> None:
    for doc in parsed:
        chunks, parents = section_chunks(doc, target_words=90)
        for c in chunks:
            parent = parents[c.parent_id]
            assert parent.section_path == c.section_path
            assert c.index_text.startswith(f"{doc.title} | {c.section_path}")
            assert c.text in parent.text


def test_every_table_is_exactly_one_child(parsed: list[ParsedDocument]) -> None:
    for doc in parsed:
        chunks, _ = section_chunks(doc)
        tables = [b for b in doc.blocks if b.kind == "table"]
        table_chunks = [c for c in chunks if c.kind == "table"]
        assert len(table_chunks) == len(tables)
        for t, c in zip(tables, table_chunks, strict=True):
            assert t.text in c.text
            assert parse_markdown_table(c.text)[0], "header kept with rows"


def test_text_children_respect_word_budget(parsed: list[ParsedDocument]) -> None:
    for doc in parsed:
        chunks, _parents = section_chunks(doc, target_words=60)
        for c in chunks:
            if c.kind != "text":
                continue
            n_segments = c.text.count("\n\n") + 1
            assert n_segments == 1 or word_count(c.text) <= 60


def test_naive_windows_cut_tables_away_from_headers(parsed: list[ParsedDocument]) -> None:
    """The motivation for ADR 0001: fixed windows separate rows from their table header."""
    orphaned = 0
    for doc in parsed:
        chunks, parents = naive_chunks(doc, window_words=90, overlap_words=15)
        assert all(word_count(c.text) <= 90 for c in chunks)
        assert all(parents[c.parent_id].section_path == "" for c in chunks)
        for c in chunks:
            header, rows = parse_markdown_table(c.text)
            if rows and not header:
                orphaned += 1
    assert orphaned > 20


def test_chunk_corpus_strategies(parsed: list[ParsedDocument]) -> None:
    sec, sec_parents = chunk_corpus(parsed, "section")
    nav, nav_parents = chunk_corpus(parsed, "naive")
    assert len({c.chunk_id for c in sec}) == len(sec)
    assert len(sec_parents) < len(sec)
    assert len(nav_parents) == len(nav)
