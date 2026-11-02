"""Perturbation stress test for the claim verifier.

The default extractive generator rarely produces unsupported claims, so the verifier is also
tested directly: for every gold fact of the test split, build the true claim from the gold evidence
unit (phrased about the question's subject) and three corrupted variants, and ask the verifier to
judge each against the gold section:

* ``numeric``  — the fact's number changed (e.g. 6% → 12%);
* ``entity``   — the subject replaced with another product of the same family;
* ``negation`` — "not" inserted after the first modal/auxiliary verb (sentence evidence only).

Reported per type: detection rate (claim rejected). For true claims: false-alarm rate.
"""

from __future__ import annotations

import re
from typing import Any

from insurance_policy_rag.generate.evidence import EvidenceUnit, units_from_parent
from insurance_policy_rag.models import Parent
from insurance_policy_rag.providers.local_grounded import compose
from insurance_policy_rag.retrieve.hybrid import HybridRetriever
from insurance_policy_rag.retrieve.query_rewrite import analyze
from insurance_policy_rag.verify.nli_verifier import EntailmentScorer, LexicalEntailmentScorer

_MODAL = re.compile(r"\b(may|will|must|shall|is|are|can)\b")
_NUM = re.compile(r"(\$?)(\d[\d,]*(?:\.\d+)?)")


def perturb_number(text: str, value: str) -> str | None:
    m = _NUM.search(value)
    if not m or value not in text:
        return None
    raw = m.group(2).replace(",", "")
    num = float(raw)
    new = num * 2 if num else 5.0
    fmt = f"{new:,.2f}" if "." in raw else f"{int(new):,}"
    return text.replace(value, value.replace(m.group(2), fmt), 1)


def negate(text: str) -> str | None:
    if _MODAL.search(text) is None or re.search(r"\bnot\b", text):
        return None
    return _MODAL.sub(lambda m: f"{m.group(1)} not", text, count=1)


def _find_unit(parent: Parent, fact: dict[str, Any], anchor: dict[str, Any]) -> EvidenceUnit | None:
    for u in units_from_parent(parent):
        if u.page != anchor["page"]:
            continue
        if anchor["kind"] == "table_row" and u.kind == "row":
            cells = [c.split(": ", 1)[1] for c in anchor["evidence"].split(" — ", 1)[1].split("; ")]
            if u.cells == cells:
                return u
        elif anchor["kind"] == "paragraph" and u.kind == "sentence" and fact["value"] in u.text:
            return u
    return None


def run_verifier_stress(
    retriever: HybridRetriever,
    questions: list[dict[str, Any]],
    truth: dict[str, Any],
    scorer: EntailmentScorer | None = None,
) -> dict[str, Any]:
    scorer = scorer or LexicalEntailmentScorer(retriever.lexicon)
    lex = retriever.lexicon
    family_products: dict[str, list[str]] = {}
    for doc in truth.values():
        if doc["product"] and doc["family"] != "supplement":
            family_products.setdefault(doc["family"], []).append(doc["product"])
    outcomes: dict[str, list[bool]] = {"true": [], "numeric": [], "entity": [], "negation": []}
    examples: dict[str, list[dict[str, Any]]] = {k: [] for k in outcomes}
    for q in questions:
        if q["expected"] not in ("answer", "correct_premise"):
            continue
        mentions = analyze(q["question"], lex).mentions
        for g in q["gold"]:
            # Phrase the claim about the entity that owns this gold document (matters for
            # cross-document questions, which name two products).
            subject = next(
                (
                    m
                    for m in mentions
                    if g["doc_id"] in m.entity.doc_ids and m.entity.kind != "insurer"
                ),
                None,
            )
            fact = truth[g["doc_id"]]["facts"][g["fact"]]
            anchor = fact["anchors"][0]
            parent = next(
                (
                    p
                    for p in retriever.parents.values()
                    if p.doc_id == g["doc_id"] and p.section_path == anchor["section_path"]
                ),
                None,
            )
            if parent is None:
                continue
            unit = _find_unit(parent, fact, anchor)
            if unit is None:
                continue
            claim = compose(unit, subject)
            variants: dict[str, str | None] = {"true": claim}
            variants["numeric"] = perturb_number(claim, fact["value"])
            variants["negation"] = negate(claim) if unit.kind == "sentence" else None
            variants["entity"] = None
            if subject is not None and subject.entity.kind == "product":
                fam = truth[g["doc_id"]]["family"]
                if fam == "supplement":
                    fam = "variable_annuity"
                others = [p for p in family_products.get(fam, []) if p != subject.entity.name]
                if others and subject.surface in claim:
                    variants["entity"] = claim.replace(subject.surface, others[0])
            for kind, text in variants.items():
                if text is None:
                    continue
                res = scorer.score(text, g["doc_id"], parent)
                rejected = not res.supported
                outcomes[kind].append(rejected)
                if len(examples[kind]) < 3 and (rejected == (kind == "true")):
                    examples[kind].append({"claim": text, "score": res.score, "reason": res.reason})

    def rate(xs: list[bool]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "n": {k: len(v) for k, v in outcomes.items()},
        "false_alarm_rate_true_claims": rate(outcomes["true"]),
        "detection_rate": {k: rate(v) for k, v in outcomes.items() if k != "true"},
        "failure_examples": examples,
    }
