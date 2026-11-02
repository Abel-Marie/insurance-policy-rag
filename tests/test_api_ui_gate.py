from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from insurance_policy_rag.api import app as api
from insurance_policy_rag.audit.logger import AuditLogger
from insurance_policy_rag.config import REPO_ROOT
from insurance_policy_rag.evals.gate import check, load_thresholds
from insurance_policy_rag.generate.schema import Citation
from insurance_policy_rag.models import ParsedDocument
from insurance_policy_rag.pipeline import RagPipeline
from insurance_policy_rag.retrieve.hybrid import HybridRetriever
from insurance_policy_rag.ui.render import citation_label, highlight_html, pdf_page_png

Built = tuple[Path, list[dict[str, Any]], dict[str, Any]]


@pytest.fixture()
def client(
    retriever: HybridRetriever, parsed: list[ParsedDocument], built: Built, tmp_path: Path
) -> TestClient:
    pipe = RagPipeline(retriever, audit=AuditLogger(tmp_path / "audit.jsonl"), threshold=0.42)
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipe
    api.app.dependency_overrides[api.get_corpus] = lambda: ({d.doc_id: d for d in parsed}, built[1])
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_api_ask_health_and_pages(client: TestClient, tmp_path: Path) -> None:
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["provider"] == "local_grounded"
    assert health["abstention_threshold"] == 0.42
    r = client.post(
        "/ask",
        json={"question": "What surrender charge applies in contract year 3 of the Horizon VA?"},
    )
    assert r.status_code == 200
    body = r.json()
    assert not body["abstained"] and "6%" in body["answer"]
    cite = body["sentences"][0]["citations"][0]
    page = client.get(f"/documents/{cite['doc_id']}/pages/{cite['page']}").json()
    assert any("| 3 | 6% |" in b["text"] for b in page["blocks"])
    assert client.get("/documents/nope/pages/1").status_code == 404
    assert client.get(f"/documents/{cite['doc_id']}/pages/99").status_code == 404
    assert len(client.get("/documents").json()) == 35
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    log = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(log[-1])["citations"][0]["doc_id"] == "aur-va-horizon"


def test_api_abstains_and_declines(client: TestClient) -> None:
    r = client.post("/ask", json={"question": "Which reinsurer backs the Horizon VA?"}).json()
    assert r["abstained"] and r["answer"].startswith("I cannot verify")
    r = client.post("/ask", json={"question": "Should I buy the Horizon VA?"}).json()
    assert r["abstain_reason"] == "out_of_scope"


def test_ui_render_helpers(built: Built) -> None:
    out, _, _ = built
    png = pdf_page_png(out / "aur-va-horizon.pdf", 3, "| 3 | 6% |", zoom=0.5)
    assert png[:4] == b"\x89PNG"
    assert highlight_html("Fee <b> is $30.", "$30") == "Fee &lt;b&gt; is <mark>$30</mark>."
    assert "<mark>6%</mark>" in highlight_html("| 3 | 6% |", "| 3 | 6% |".replace("3", "9"))
    c = Citation(
        doc_id="d",
        form_number="F-1",
        page=2,
        section_path="5. A > 5.1 Surrender Charge",
        chunk_id="x",
        quote_span="q",
    )
    assert citation_label(c) == "d · form F-1 · p. 2 · 5.1 Surrender Charge"


def test_gate_logic_and_committed_thresholds() -> None:
    th = load_thresholds(REPO_ROOT / "evals" / "thresholds.yaml")
    assert th["split"] == "test" and th["config"] == "verified"
    ok = {k: 1.0 for k in th["min"]} | {k: 0.0 for k in th["max"]}
    assert check(ok, th) == []
    bad = ok | {"unsupported_claim_rate": 0.5, "answer_accuracy": None}
    problems = check(bad, th)
    assert any("unsupported_claim_rate" in p for p in problems)
    assert any("answer_accuracy" in p for p in problems)


def test_regression_gate_passes_on_current_code() -> None:
    """The CI hallucination gate: run the shipped configuration on the test split."""
    from insurance_policy_rag.evals.run import EvalContext, run_gate

    problems, summary = run_gate(EvalContext())
    assert problems == [], problems
    assert summary["n"] == 100
