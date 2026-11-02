from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
import yaml

from insurance_policy_rag.config import REPO_ROOT
from insurance_policy_rag.ingest.corpus_builder import verify_against_manifest

Built = tuple[Path, list[dict[str, Any]], dict[str, Any]]

# Guard against accidentally using real company names in the synthetic corpus.
REAL_NAME_DENYLIST = [
    "Prudential",
    "MetLife",
    "Jackson National",
    "Lincoln Financial",
    "Allianz",
    "Nationwide",
    "Transamerica",
    "Brighthouse",
    "Pacific Life",
    "New York Life",
    "Northwestern Mutual",
    "MassMutual",
    "Guardian Life",
    "Principal Financial",
    "Protective Life",
    "Athene",
    "Corebridge",
    "John Hancock",
    "Thrivent",
    "Securian",
    "Mutual of Omaha",
    "Penn Mutual",
    "Ameritas",
    "Global Atlantic",
    "Symetra",
    "Equitable Financial",
]


def test_corpus_matches_committed_manifest(built: Built) -> None:
    _, entries, _ = built
    assert verify_against_manifest(entries, REPO_ROOT / "corpus" / "manifest.yaml") == []


def test_manifest_schema_and_counts(built: Built) -> None:
    manifest = yaml.safe_load((REPO_ROOT / "corpus" / "manifest.yaml").read_text(encoding="utf-8"))
    docs = manifest["documents"]
    assert manifest["synthetic"] is True
    assert len(docs) == 35
    required = {
        "doc_id",
        "title",
        "insurer_or_source",
        "form_number",
        "effective_date",
        "document_type",
        "url",
        "sha256",
        "pages",
    }
    for d in docs:
        assert required <= d.keys()
        assert re.fullmatch(r"[0-9a-f]{64}", d["sha256"])
    types = Counter(d["document_type"] for d in docs)
    assert types["sec_form_n4_prospectus"] == 8
    assert types["sec_form_n6_prospectus"] == 4
    assert types["state_regulation"] == 4
    assert sum(1 for d in docs if d["format"] == "pdf") == 25
    assert sum(d["pages"] for d in docs) > 100


def test_every_fact_rendered_with_value_in_evidence(built: Built) -> None:
    _, _, truth = built
    n = 0
    for doc_id, doc in truth.items():
        for key, fact in doc["facts"].items():
            assert fact["anchors"], (doc_id, key)
            for anchor in fact["anchors"]:
                assert fact["value"] in anchor["evidence"], (doc_id, key, anchor["evidence"])
                assert anchor["page"] >= 1
            n += 1
    assert n > 600


def test_variable_annuities_have_seven_year_tables(built: Built) -> None:
    out, _, truth = built
    for doc_id, doc in truth.items():
        if doc["doc_type"] != "sec_form_n4_prospectus":
            continue
        years = [k for k in doc["facts"] if k.startswith("surrender_y")]
        assert len(years) == 7, doc_id
        pdf = pymupdf.open(out / f"{doc_id}.pdf")
        assert pdf.page_count >= 4
        pdf.close()


def test_horizon_va_matches_spec_example(built: Built) -> None:
    _, _, truth = built
    facts = truth["aur-va-horizon"]["facts"]
    assert facts["surrender_y3"]["value"] == "6%"  # "no surrender charge in year 3" is false


def test_no_real_company_names(built: Built) -> None:
    out, _, _ = built
    texts = [p.read_text(encoding="utf-8") for p in out.glob("*.md")]
    for pdf_path in out.glob("*.pdf"):
        with pymupdf.open(pdf_path) as pdf:
            texts.append("".join(page.get_text() for page in pdf))
    blob = "\n".join(texts)
    for name in REAL_NAME_DENYLIST:
        assert name not in blob, name
