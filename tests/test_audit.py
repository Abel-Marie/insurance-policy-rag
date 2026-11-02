from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from insurance_policy_rag.audit.logger import AuditLogger
from insurance_policy_rag.audit.pii_redactor import PresidioRedactor, RegexPIIRedactor, luhn_ok
from insurance_policy_rag.config import REPO_ROOT
from insurance_policy_rag.pipeline import RagPipeline
from insurance_policy_rag.retrieve.hybrid import HybridRetriever


def test_regex_redactor_covers_common_pii() -> None:
    text = (
        "My name is Dana Whitfield, SSN 123-45-6789, born 04/12/1961, email dana.w@example.com, "
        "phone (555) 201-3344, card 4111 1111 1111 1111, policy number HZ-88812345, "
        "living at 42 Maple Grove Lane. What is the free look period?"
    )
    out, counts = RegexPIIRedactor().redact(text)
    for raw in [
        "Dana Whitfield",
        "123-45-6789",
        "04/12/1961",
        "dana.w@example.com",
        "201-3344",
        "4111",
        "HZ-88812345",
        "Maple Grove",
    ]:
        assert raw not in out, raw
    assert counts == {
        "PERSON": 1,
        "SSN": 1,
        "DATE": 1,
        "EMAIL": 1,
        "PHONE": 1,
        "CREDIT_CARD": 1,
        "ACCOUNT_NUMBER": 1,
        "ADDRESS": 1,
    }
    assert out.endswith("What is the free look period?")


def test_redactor_leaves_policy_content_alone() -> None:
    q = "What surrender charge applies in contract year 3 of the Horizon VA at age 67, $10,000?"
    assert RegexPIIRedactor().redact(q) == (q, {})
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    # 16 digits that fail the Luhn check are not treated as a card number.
    assert "<CREDIT_CARD>" not in RegexPIIRedactor().redact("ref 1234 5678 9012 3456")[0]


def test_presidio_adapter_with_fakes() -> None:
    analyzer = SimpleNamespace(
        analyze=lambda text, language: [SimpleNamespace(entity_type="PERSON")]
    )
    anonymizer = SimpleNamespace(
        anonymize=lambda text, analyzer_results: SimpleNamespace(text="<PERSON> asked")
    )
    assert PresidioRedactor(analyzer, anonymizer).redact("Ann asked") == (
        "<PERSON> asked",
        {"PERSON": 1},
    )


def test_audit_log_is_redacted_and_traceable(retriever: HybridRetriever, tmp_path: Path) -> None:
    log = tmp_path / "audit.jsonl"
    pipe = RagPipeline(retriever, audit=AuditLogger(log, hmac_key="k"), threshold=0.42)
    q = "I am Jordan Reyes (jordan@example.com). What surrender charge applies in contract year 3 "
    q += "of the Horizon Variable Annuity?"
    pipe.answer(q, verify=True)
    pipe.answer("Should I put my savings into the Horizon VA?")
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    first: dict[str, Any] = lines[0]
    raw = log.read_text(encoding="utf-8")
    assert "Jordan" not in raw and "jordan@example.com" not in raw
    assert first["pii_redacted"] == {"PERSON": 1, "EMAIL": 1}
    assert first["citations"][0]["doc_id"] == "aur-va-horizon"
    assert first["verified"] and len(first["question_hmac"]) == 64
    assert lines[1]["abstain_reason"] == "out_of_scope"


def test_terraform_files_cover_required_services() -> None:
    azure = (REPO_ROOT / "infra" / "azure" / "main.tf").read_text(encoding="utf-8")
    aws = (REPO_ROOT / "infra" / "aws" / "main.tf").read_text(encoding="utf-8")
    for needle in [
        "azurerm_cognitive_account",
        "azurerm_search_service",
        "azurerm_container_app",
        "azurerm_key_vault",
    ]:
        assert needle in azure
    for needle in ["bedrock:InvokeModel", "aws_db_instance", "aws_secretsmanager_secret"]:
        assert needle in aws
    for text in (azure, aws):
        assert text.count("{") == text.count("}")
        assert "NEVER applied" in text
