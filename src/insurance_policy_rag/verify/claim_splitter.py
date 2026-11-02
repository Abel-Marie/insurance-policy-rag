"""Split answer sentences into atomic claims.

Rules (deterministic, conservative — when unsure, keep the sentence whole):

* Table statements ``"<Table> for the X: Label v, Col A a, Col B b."`` become one claim per value
  column, each keeping the row label: ``"<Table> for the X: Label v, Col A a."``.
* Clauses separated by semicolons become separate claims.
* A parenthetical containing a number becomes its own claim.
* ``", and"`` splits a sentence only when both sides contain a number.
* A lead-in naming the subject ("Under the Horizon VA, ...") is carried into every clause so each
  claim can be checked for entity consistency on its own.
"""

from __future__ import annotations

import re

from insurance_policy_rag.generate.schema import CORRECTION_PREFIX
from insurance_policy_rag.text import extract_numbers

_ROW = re.compile(r"^(?P<prefix>[^:]{3,120}):\s(?P<pairs>.+?)\.?$")
_LEAD = re.compile(r"^(?P<lead>(?:Under|According to|In|For) (?:the )?[^,]{2,80}),\s+(?P<rest>.+)$")
_PAREN = re.compile(r"\s*\(([^()]*\d[^()]*)\)")


def _split_row(sentence: str) -> list[str] | None:
    m = _ROW.match(sentence)
    if not m:
        return None
    pairs = [p.strip() for p in m.group("pairs").split(", ")]
    if len(pairs) < 2 or not all(re.search(r"\S+\s+\S+", p) for p in pairs):
        return None
    label, values = pairs[0], pairs[1:]
    if len(values) == 1:
        return [sentence]
    return [f"{m.group('prefix')}: {label}, {v}." for v in values]


def split_claims(sentence: str) -> list[str]:
    sentence = " ".join(sentence.split())
    # A premise correction asserts the evidence that follows the fixed prefix.
    sentence = sentence.removeprefix(CORRECTION_PREFIX)
    if not sentence:
        return []
    row = _split_row(sentence)
    if row is not None:
        return row
    lead = ""
    body = sentence
    if m := _LEAD.match(sentence):
        lead, body = m.group("lead") + ", ", m.group("rest")
    claims: list[str] = []
    for paren in _PAREN.findall(body):
        claims.append(paren.strip())
    body = _PAREN.sub("", body)
    for clause in re.split(r";\s+", body):
        parts = re.split(r",\s+and\s+", clause)
        if len(parts) == 2 and all(extract_numbers(p) for p in parts):
            claims.extend(parts)
        else:
            claims.append(clause)
    out = []
    for c in claims:
        c = c.strip().rstrip(".")
        if not c:
            continue
        out.append(f"{lead}{c[0].lower() + c[1:] if lead else c}.")
    return out or [sentence]
