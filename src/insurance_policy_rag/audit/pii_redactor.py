"""PII redaction for the query audit log.

:class:`RegexPIIRedactor` is the offline default: deterministic recognisers for US SSNs, payment
card numbers (Luhn-checked), e-mail addresses, phone numbers, dates (e.g. dates of birth), policy /
contract / account numbers introduced by a keyword, street addresses, and names introduced by
"my name is" / "I am". It is a pattern-based substitute for Microsoft Presidio, not a trained NER
model: it will miss names and addresses written without those cues.

:class:`PresidioRedactor` wraps ``presidio-analyzer`` / ``presidio-anonymizer`` (not installed by
default; requires a spaCy model) behind the same ``redact`` interface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol


class Redactor(Protocol):
    def redact(self, text: str) -> tuple[str, dict[str, int]]: ...


def luhn_ok(digits: str) -> bool:
    nums = [int(d) for d in digits][::-1]
    total = 0
    for i, n in enumerate(nums):
        if i % 2:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class Recognizer:
    label: str
    pattern: re.Pattern[str]
    group: int = 0


RECOGNIZERS = [
    Recognizer("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    Recognizer("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    Recognizer(
        "ACCOUNT_NUMBER",
        re.compile(
            r"\b(?:policy|contract|account|certificate|member)\s*(?:no\.?|number|#|id)?\s*[:#]?\s*"
            r"((?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{5,})\b",
            re.IGNORECASE,
        ),
        group=1,
    ),
    Recognizer(
        "PHONE",
        re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"),
    ),
    Recognizer(
        "DATE", re.compile(r"\b(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01])[/-](?:19|20)\d{2}\b")
    ),
    Recognizer(
        "ADDRESS",
        re.compile(
            r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|"
            r"Boulevard|Blvd|Court|Ct|Way)\b\.?"
        ),
    ),
    Recognizer(
        "PERSON",
        re.compile(r"\b(?i:my name is|i am|i'm)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"),
        group=1,
    ),
]
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


class RegexPIIRedactor:
    def redact(self, text: str) -> tuple[str, dict[str, int]]:
        counts: dict[str, int] = {}

        def card(m: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", m.group(0))
            if 13 <= len(digits) <= 19 and luhn_ok(digits):
                counts["CREDIT_CARD"] = counts.get("CREDIT_CARD", 0) + 1
                return "<CREDIT_CARD>"
            return m.group(0)

        text = _CARD.sub(card, text)
        for rec in RECOGNIZERS:

            def sub(m: re.Match[str], rec: Recognizer = rec) -> str:
                counts[rec.label] = counts.get(rec.label, 0) + 1
                if rec.group:
                    start, end = m.span(rec.group)
                    s0 = m.start()
                    full = m.group(0)
                    return f"{full[: start - s0]}<{rec.label}>{full[end - s0 :]}"
                return f"<{rec.label}>"

            text = rec.pattern.sub(sub, text)
        return text, counts


class PresidioRedactor:
    """Microsoft Presidio adapter (optional; ``pip install presidio-analyzer
    presidio-anonymizer`` and a spaCy model)."""

    def __init__(self, analyzer: Any = None, anonymizer: Any = None) -> None:
        if analyzer is None or anonymizer is None:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine

            analyzer, anonymizer = AnalyzerEngine(), AnonymizerEngine()
        self.analyzer, self.anonymizer = analyzer, anonymizer

    def redact(self, text: str) -> tuple[str, dict[str, int]]:
        results = self.analyzer.analyze(text=text, language="en")
        counts: dict[str, int] = {}
        for r in results:
            counts[r.entity_type] = counts.get(r.entity_type, 0) + 1
        return self.anonymizer.anonymize(text=text, analyzer_results=results).text, counts
