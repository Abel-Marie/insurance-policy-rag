"""Deterministic grounded citation synthesizer (the default, offline provider).

It is *extractive*: for each sub-query it selects the best evidence unit (sentence or table row)
from the retrieved parent sections, scoring units by IDF-weighted coverage of the question's
attribute terms, table-row slot match (contract year / age band), agreement with the question's
subject entity, and retrieval rank. The chosen unit is phrased as an answer about the question's
subject — exactly the step where a language model can misattribute a value retrieved from a
different product. That behaviour is intended: it gives the verifier (ADR 0003) a realistic
failure mode to catch, and it is measured rather than hidden.

Every sentence cites the unit it was built from.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable

from insurance_policy_rag.generate.evidence import EvidenceUnit, units_from_parent
from insurance_policy_rag.generate.schema import AnswerSentence, DraftAnswer
from insurance_policy_rag.providers.base import Context
from insurance_policy_rag.retrieve.entities import EntityLexicon, Mention
from insurance_policy_rag.retrieve.query_rewrite import QueryAnalysis, SubQuery, term_group
from insurance_policy_rag.retrieve.rerank import entity_agreement
from insurance_policy_rag.text import content_terms, extract_numbers, label_matches

_GENERIC_REF = re.compile(r"\b(?:the|this) (Contract|Policy|contract|policy)\b")
_LOWERABLE = {
    "The",
    "You",
    "We",
    "Each",
    "If",
    "A",
    "An",
    "Beginning",
    "Except",
    "Any",
    "This",
    "Most",
    "Some",
    "On",
    "No",
    "All",
    "Outstanding",
    "Expenses",
    "Withdrawals",
    "Rider",
    "Death",
    "Loan",
}


SYNONYM_CREDIT = 0.7
TITLE_CREDIT = 0.5


def alignment(terms: list[str], text: str, title: str, idf: Callable[[str], float]) -> float:
    """IDF-weighted share of attribute terms covered by ``text``. Exact stem matches count fully,
    synonym matches 0.7 (1.0 if the exact term is also in the title), matches only in the title
    (section path / table caption) 0.5."""
    if not terms:
        return 0.0
    stems = set(content_terms(text))
    title_stems = set(content_terms(title))
    total = sum(idf(t) for t in terms)
    got = 0.0
    for t in terms:
        group = term_group(t)
        if t in stems:
            got += idf(t)
        elif group & stems:
            got += (1.0 if t in title_stems else SYNONYM_CREDIT) * idf(t)
        elif group & title_stems:
            got += TITLE_CREDIT * idf(t)
    return got / total if total else 0.0


def phrase_overlap(terms: list[str], text: str) -> float:
    """Share of the question's adjacent attribute-term pairs that also appear adjacently."""
    pairs = set(itertools.pairwise(terms))
    if not pairs:
        return 0.0
    seq = content_terms(text)
    return len(pairs & set(itertools.pairwise(seq))) / len(pairs)


def slot_score(unit: EvidenceUnit, slots: dict[str, int]) -> float:
    if unit.kind != "row" or not slots or not unit.cells:
        return 0.0
    results = [label_matches(unit.cells[0], v) for v in slots.values()]
    if any(r is True for r in results):
        return 0.6
    if results and all(r is False for r in results):
        return -0.6
    return 0.0


def subject_phrase(subject: Mention) -> tuple[str, str]:
    """(lead-in, noun phrase) for phrasing a sentence about the question's subject."""
    kind, surface = subject.entity.kind, subject.surface
    if kind == "jurisdiction":
        return f"In {surface}", surface
    if kind == "insurer":
        return f"For {surface}", surface
    if kind == "document":
        return f"According to the {surface}", f"the {surface}"
    return f"Under the {surface}", f"the {surface}"


def compose(unit: EvidenceUnit, subject: Mention | None) -> str:
    if unit.kind == "row":
        pairs = (
            [f"{h} {c}" for h, c in zip(unit.header, unit.cells, strict=True)]
            if unit.header and len(unit.header) == len(unit.cells)
            else unit.cells
        )
        about = f" for {subject_phrase(subject)[1]}" if subject else ""
        return f"{unit.table_name}{about}: {', '.join(pairs)}."
    text = unit.text
    if subject is None or subject.surface.lower() in text.lower():
        return text
    if subject.entity.kind == "product":
        new, n = _GENERIC_REF.subn(lambda m: f"the {subject.surface} {m.group(1)}", text, count=1)
        if n:
            return new
    lead, _ = subject_phrase(subject)
    first, _, rest = text.partition(" ")
    if first in _LOWERABLE:
        text = f"{first.lower()} {rest}"
    return f"{lead}, {text}"


class LocalGroundedProvider:
    name = "local_grounded"

    def __init__(self, lexicon: EntityLexicon, idf: Callable[[str], float]) -> None:
        self.lexicon = lexicon
        self.idf = idf

    def score(self, unit: EvidenceUnit, sub: SubQuery) -> tuple[float, float]:
        """(total score, attribute alignment) of one evidence unit for one sub-query."""
        cov = alignment(sub.terms, unit.rendered, f"{unit.section_path} {unit.caption}", self.idf)
        total = cov + slot_score(unit, sub.slots) + 0.1 / (1 + unit.rank)
        total += 0.4 * entity_agreement(sub, unit.doc_id, self.lexicon)
        if sub.define and unit.text.lower().startswith(sub.define.lower() + ":"):
            total += 0.8  # the unit *is* the definition of the asked term
        if sub.expects_number:
            has_number = bool(extract_numbers(self.lexicon.strip_mentions(unit.rendered)))
            total += 0.3 if has_number else -0.2
        if unit.kind == "sentence" and unit.text.startswith("If "):
            condition = unit.text.split(",", 1)[0]
            cond_terms = {t for t in content_terms(condition) if t != "if"}
            asked = {s for t in sub.terms for s in term_group(t)}
            if cond_terms and not cond_terms & asked:
                total -= 0.4  # a condition the question never mentions: a narrower answer
        total += 0.3 * phrase_overlap(sub.terms, unit.rendered)
        return total, cov

    def generate(
        self, question: str, analysis: QueryAnalysis, contexts: list[Context]
    ) -> DraftAnswer:
        units = [u for c in contexts for u in units_from_parent(c.parent, c.rank)]
        # Greedy assignment: each sub-query gets its own unit, best-scoring pairs first.
        scored = []
        for i, sub in enumerate(analysis.subqueries):
            for j, u in enumerate(units):
                total, cov = self.score(u, sub)
                if cov > 0.0:
                    scored.append((total, i, j))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        chosen: dict[int, int] = {}
        used_units: set[tuple[str, int]] = set()
        for _, i, j in scored:
            key = (units[j].parent_id, units[j].span_start)
            if i in chosen or key in used_units:
                continue
            chosen[i] = j
            used_units.add(key)
        sentences = [
            AnswerSentence(
                text=compose(units[j], analysis.subqueries[i].subject),
                citations=[units[j].citation()],
                subquery=i,
            )
            for i, j in sorted(chosen.items())
        ]
        return DraftAnswer(sentences=sentences, abstained=not sentences, provider=self.name)
