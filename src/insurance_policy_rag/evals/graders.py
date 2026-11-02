"""Graders for answers, citations, abstention and faithfulness.

Faithfulness is judged against the corpus builder's **ground truth** (the text the builder
rendered for each document), never against the pipeline's retrieved chunks or its own verifier.
A sentence (or claim) is *supported* if at least one document it cites

1. is consistent with every product / insurer / jurisdiction / document the sentence names,
2. contains one ground-truth unit (sentence or table row) holding every number in the sentence,
3. and that unit covers at least 60% of the sentence's content words.

Answer correctness requires every gold key fact to appear in the answer text (after number
normalisation). These are lexical checks: they cannot recognise a correct paraphrase that drops
the exact value, which the extractive default generator never does but an LLM might.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any

from insurance_policy_rag.generate.schema import AnswerSentence, PipelineResponse
from insurance_policy_rag.retrieve.entities import EntityLexicon
from insurance_policy_rag.text import (
    content_terms,
    extract_numbers,
    normalize_numbers,
    split_sentences,
)
from insurance_policy_rag.verify.claim_splitter import split_claims

SUPPORT_COVERAGE = 0.6
ANSWERABLE = ("single_fact", "numeric_table", "definition", "multi_hop", "cross_doc")
SHOULD_ABSTAIN = ("unanswerable", "out_of_scope")
_FRAME = frozenset({"under", "according", "accord", "per"})


def normalize(text: str) -> str:
    text = normalize_numbers(text).lower()
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"(\d)-(day|year|month)", r"\1 \2s", text)
    return " ".join(text.split())


def contains_fact(answer: str, fact: str) -> bool:
    a, f = normalize(answer), normalize(fact)
    ordinal = r"(?:st|nd|rd|th)?" if f.isdigit() else ""  # "100" matches "100th birthday"
    return re.search(r"(?<![\w.$])" + re.escape(f) + ordinal + r"(?![\w])", a) is not None


@dataclass
class _Unit:
    stems: set[str]
    numbers: set[float]


class GroundTruthJudge:
    def __init__(self, truth: dict[str, Any], lexicon: EntityLexicon) -> None:
        self.lexicon = lexicon
        self.units: dict[str, list[_Unit]] = {}
        for doc_id, doc in truth.items():
            units = []
            for u in doc["units"]:
                pieces = [u["text"]] if u["kind"] == "table_row" else split_sentences(u["text"])
                for piece in pieces:
                    units.append(
                        _Unit(
                            set(content_terms(piece + " " + u["section_path"])),
                            set(extract_numbers(piece)),
                        )
                    )
            self.units[doc_id] = units

    def support(self, text: str, cited_docs: list[str]) -> tuple[bool, str]:
        if not cited_docs:
            return False, "no citation"
        mentions = self.lexicon.find(text)
        stripped = self.lexicon.strip_mentions(text)
        numbers = set(extract_numbers(stripped))
        terms = [t for t in content_terms(stripped) if t not in _FRAME]
        reason = "no supporting unit"
        for doc_id in dict.fromkeys(cited_docs):
            wrong = [m.surface for m in mentions if doc_id not in m.entity.doc_ids]
            if wrong:
                reason = f"entity mismatch: {wrong[0]} not in {doc_id}"
                continue
            for unit in self.units.get(doc_id, []):
                if not numbers <= unit.numbers:
                    continue
                if not terms:
                    return True, "ok"
                cov = sum(1 for t in terms if t in unit.stems) / len(terms)
                if cov >= SUPPORT_COVERAGE:
                    return True, "ok"
        return False, reason

    def sentence_supported(self, s: AnswerSentence) -> tuple[bool, str]:
        return self.support(s.text, [c.doc_id for c in s.citations])


def grade(q: dict[str, Any], resp: PipelineResponse, judge: GroundTruthJudge) -> dict[str, Any]:
    category = q["category"]
    gold_docs = {g["doc_id"] for g in q.get("gold", [])}
    gold_pages = {(g["doc_id"], a["page"]) for g in q.get("gold", []) for a in g["anchors"]}
    final = list(resp.sentences)
    if resp.premise_correction is not None:
        final.append(resp.premise_correction)
    sentences = []
    claims = []
    for s in final:
        ok, why = judge.sentence_supported(s)
        docs = [c.doc_id for c in s.citations]
        sentences.append(
            {
                "text": s.text,
                "role": s.role,
                "citations": [
                    {"doc_id": c.doc_id, "page": c.page, "section_path": c.section_path}
                    for c in s.citations
                ],
                "supported_gt": ok,
                "why": why,
            }
        )
        for claim in split_claims(s.text):
            c_ok, c_why = judge.support(claim, docs)
            claims.append({"claim": claim, "supported_gt": c_ok, "why": c_why})
    verifier = [
        {
            "claim": v.claim,
            "verifier_supported": v.supported,
            "verifier_score": v.score,
            "verifier_reason": v.reason,
            "supported_gt": judge.support(v.claim, v.cited_docs)[0],
        }
        for v in resp.claims
    ]
    answer_text = " ".join(s.text for s in resp.sentences)
    result: dict[str, Any] = {
        "id": q["id"],
        "split": q["split"],
        "category": category,
        "question": q["question"],
        "expected": q["expected"],
        "abstained": resp.abstained,
        "abstain_reason": resp.abstain_reason,
        "answer": resp.answer,
        "sentences": sentences,
        "claims": claims,
        "verifier": verifier,
        "pruned": [s.text for s in resp.pruned],
        "premise_correction": resp.premise_correction.text if resp.premise_correction else None,
        "confidence": resp.confidence,
        "latency_ms": resp.latency_ms,
        "retrieved": resp.retrieved,
    }
    cites = [c for s in resp.sentences for c in s.citations]
    if category in ANSWERABLE:
        result["correct"] = (not resp.abstained) and all(
            contains_fact(answer_text, f) for f in q["key_facts"]
        )
        if cites:
            result["citation_doc_precision"] = sum(c.doc_id in gold_docs for c in cites) / len(
                cites
            )
            result["citation_page_accuracy"] = sum(
                (c.doc_id, c.page) in gold_pages for c in cites
            ) / len(cites)
    if category == "false_premise":
        pc = resp.premise_correction
        result["premise_corrected"] = bool(
            pc is not None and all(contains_fact(pc.text, f) for f in q["key_facts"])
        )
    if q.get("premise_is_true"):
        result["true_premise_flagged"] = resp.premise_correction is not None
    return result


def _rate(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def is_error(r: dict[str, Any]) -> bool:
    """An answered question is an error if it should have been abstained, is wrong, failed to
    correct a false premise, or contains a sentence the ground truth does not support."""
    if r["abstained"]:
        return False
    if r["category"] in SHOULD_ABSTAIN:
        return True
    if r["category"] in ANSWERABLE and not r.get("correct"):
        return True
    if r["category"] == "false_premise" and not r.get("premise_corrected"):
        return True
    return any(not s["supported_gt"] for s in r["sentences"])


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    answerable = [r for r in results if r["category"] in ANSWERABLE]
    should = [r for r in results if r["category"] in SHOULD_ABSTAIN]
    abstained = [r for r in results if r["abstained"]]
    tp = sum(1 for r in should if r["abstained"])
    sents = [s for r in results for s in r["sentences"]]
    claims = [c for r in results for c in r["claims"]]
    answered = [r for r in results if not r["abstained"]]
    fp_q = [r for r in results if r["category"] == "false_premise"]
    true_prem = [r for r in results if "true_premise_flagged" in r]
    cite_doc = [r["citation_doc_precision"] for r in answerable if "citation_doc_precision" in r]
    cite_page = [r["citation_page_accuracy"] for r in answerable if "citation_page_accuracy" in r]
    lat = sorted(r["latency_ms"] for r in results)
    ver = [v for r in results for v in r.get("verifier", [])]
    pruned_wrong = sum(1 for v in ver if not v["verifier_supported"] and not v["supported_gt"])
    pruned_right = sum(1 for v in ver if not v["verifier_supported"] and v["supported_gt"])
    kept_wrong = sum(1 for v in ver if v["verifier_supported"] and not v["supported_gt"])
    precision = _rate(tp, len(abstained))
    recall = _rate(tp, len(should))
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else None
    by_cat: dict[str, Any] = {}
    for cat in dict.fromkeys(r["category"] for r in results):
        rs = [r for r in results if r["category"] == cat]
        entry: dict[str, Any] = {
            "n": len(rs),
            "abstain_rate": _rate(sum(r["abstained"] for r in rs), len(rs)),
        }
        if cat in ANSWERABLE:
            entry["accuracy"] = _rate(sum(bool(r.get("correct")) for r in rs), len(rs))
        if cat == "false_premise":
            entry["premise_corrected"] = _rate(
                sum(bool(r.get("premise_corrected")) for r in rs), len(rs)
            )
        by_cat[cat] = entry
    return {
        "n": n,
        "answer_accuracy": _rate(sum(bool(r.get("correct")) for r in answerable), len(answerable)),
        "coverage": _rate(len(answered), n),
        "abstention_precision": precision,
        "abstention_recall": recall,
        "abstention_f1": f1,
        "false_abstention_rate_answerable": _rate(
            sum(r["abstained"] for r in answerable), len(answerable)
        ),
        "false_premise_correction_rate": _rate(
            sum(bool(r.get("premise_corrected")) for r in fp_q), len(fp_q)
        ),
        "true_premise_false_alarm_rate": _rate(
            sum(r["true_premise_flagged"] for r in true_prem), len(true_prem)
        ),
        "unsupported_sentence_rate": _rate(sum(not s["supported_gt"] for s in sents), len(sents)),
        "unsupported_claim_rate": _rate(sum(not c["supported_gt"] for c in claims), len(claims)),
        "n_sentences": len(sents),
        "n_claims": len(claims),
        "verifier_claims_checked": len(ver),
        "verifier_rejected_gt_unsupported": pruned_wrong,
        "verifier_rejected_gt_supported": pruned_right,
        "verifier_accepted_gt_unsupported": kept_wrong,
        "answered_error_rate": _rate(sum(is_error(r) for r in answered), len(answered)),
        "citation_doc_precision": round(statistics.fmean(cite_doc), 4) if cite_doc else None,
        "citation_page_accuracy": round(statistics.fmean(cite_page), 4) if cite_page else None,
        "latency_ms_p50": round(lat[len(lat) // 2], 2) if lat else None,
        "latency_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2) if lat else None,
        "by_category": by_cat,
    }
