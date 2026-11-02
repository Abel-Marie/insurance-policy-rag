"""Query analysis: scope guard, premise extraction, entity linking, decomposition and rewriting.

* **Scope guard** — personalised financial-advice requests are flagged as out of scope.
* **Premise extraction** — "Since/Given that/Because X, Y?" is split into a premise ``X`` (checked
  by the verifier) and the question ``Y``.
* **Decomposition** — comparisons naming several products/documents become one sub-query per
  entity; conjunctions ("what is A, and what is B?") become one sub-query per part.
* **Rewriting** — insurance synonyms are appended to the retrieval text (e.g. a *withdrawal
  charge* in a fixed annuity is a *surrender charge*; "cancel" means *free look*).
* **Slots** — contract/policy year and age are extracted for table-row matching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from insurance_policy_rag.retrieve.entities import EntityLexicon, Mention
from insurance_policy_rag.text import (
    ORDINALS,
    QUESTION_WORDS,
    STOPWORDS,
    content_terms,
    normalize_numbers,
    split_sentences,
    stem,
)

ADVICE_PATTERNS = [
    r"\bshould i\b",
    r"\bshould we\b",
    r"\bis it (?:a )?(?:good|wise|smart|bad|better) (?:idea|time|move|investment|choice)\b",
    r"\b(?:best|better|right) (?:investment|option|choice|product|annuity|policy)"
    r" for (?:me|us|my)\b",
    r"\bwhich (?:one|annuity|policy|product) (?:should|would you|is best)\b",
    r"\bdo you recommend\b",
    r"\bwould you (?:recommend|advise|buy)\b",
    r"\bworth (?:it|buying) for me\b",
    r"\bworth it for (?:me|us|someone)\b",
    r"\b(?:a )?(?:good|bad|right|wise|smart) (?:time|idea|investment|move|choice|option)"
    r" (?:to|for me|for us|for my)\b",
    r"\bhow should i\b",
    r"\bshould my\b",
]
_ADVICE = re.compile("|".join(ADVICE_PATTERNS), re.IGNORECASE)
_PREMISE = re.compile(
    r"^\s*(since|given that|because|as|now that|assuming that|assuming)\s+(.+?),\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_CONJ_SPLIT = re.compile(
    r",?\s+and\s+(?=(?:what|how|which|whether|is|are|does|do|when)\b)|;\s+", re.IGNORECASE
)
_YEAR = re.compile(r"\b(?:contract|policy)?\s*year\s+(\d{1,2})\b", re.IGNORECASE)
_ORD_YEAR = re.compile(r"\b(" + "|".join(ORDINALS) + r")\s+(?:contract\s+|policy\s+)?year\b", re.I)
_AGE = re.compile(r"\b(?:aged?|age is|is)\s+(\d{2})\b|\b(\d{2})[- ]year[- ]old\b", re.IGNORECASE)

# Phrase-level expansions appended to the retrieval text.
EXPANSIONS: dict[str, str] = {
    "cancel": "free look right to cancel return",
    "free look": "right to cancel return refund",
    "return the": "free look right to examine",
    "surrender charge": "withdrawal charge schedule",
    "withdrawal charge": "surrender charge schedule",
    "penalty": "surrender charge",
    "m&e": "mortality and expense risk charge",
    "lapse": "grace period reinstatement",
    "late premium": "grace period",
    "contest": "incontestability contestability",
    "glwb": "guaranteed lifetime withdrawal benefit",
    "lifetime withdrawal": "guaranteed lifetime withdrawal benefit percentage",
    "fund expense": "portfolio operating expenses",
    "fund operating": "portfolio operating expenses",
    "issue age": "older than age",
    "oldest": "maximum issue age older than",
    "nursing home": "nursing facility confined waiver",
    "terminal": "terminal illness life expectancy",
    "convert": "conversion privilege",
    "reinstat": "reinstatement lapse",
    "loan": "policy loan interest rate",
    "annual fee": "annual contract fee",
    "replac": "replacement replacing insurer",
    "senior": "consumer age or older",
}
# Token-level synonym groups used when measuring term coverage (stems).
SYNONYMS: dict[str, set[str]] = {
    "surrender": {"withdrawal"},
    "withdrawal": {"surrender"},
    "cancel": {"free", "look", "return", "examine"},
    "refund": {"cancel", "return"},
    "fee": {"charge"},
    "charge": {"fee"},
    "cost": {"charge", "fee"},
    "fund": {"portfolio"},
    "portfolio": {"fund"},
    "lapse": {"grace", "reinstat"},
    "reinstat": {"lapse"},
    "contestability": {"contest", "incontestability"},
    "incontestability": {"contest", "contestability"},
    "glwb": {"lifetime", "withdrawal"},
    "oldest": {"older", "maximum"},
    "maximum": {"older"},
    "free": {"cancel", "return", "examine"},
    "look": {"cancel", "return", "examine"},
    "convert": {"conversion"},
    "conversion": {"convert"},
    "loan": {"borrow"},
    "borrow": {"loan"},
}
# Words that frame a question but are not attributes to be found in evidence.
FRAME_WORDS = frozenset(
    {stem(w) for w in QUESTION_WORDS}
    | {
        "compare",
        "comparison",
        "difference",
        "differ",
        "longer",
        "shorter",
        "higher",
        "lower",
        "larger",
        "smaller",
        "versus",
        "vs",
        "between",
        "which",
        "owner",
        "someone",
        "person",
        "buyer",
        "customer",
        "elect",
        "elects",
        "receive",
        "would",
        "they",
        "need",
        "know",
        "want",
        "define",
        "definition",
        "mean",
        "meaning",
        "term",
        "under",
        "aged",
        "period",
        "old",
    }
)


@dataclass
class SubQuery:
    text: str  # question text for this part
    retrieval_text: str  # rewritten text sent to retrievers
    terms: list[str]  # attribute content terms (stems) used for alignment
    subject: Mention | None = None
    slots: dict[str, int] = field(default_factory=dict)
    define: str | None = None  # term whose definition is asked for
    expects_number: bool = False


@dataclass
class QueryAnalysis:
    question: str
    main: str
    premise: str | None
    out_of_scope: bool
    mentions: list[Mention]
    subqueries: list[SubQuery]
    kind: str  # "single" | "comparison" | "conjunction"

    @property
    def subject(self) -> Mention | None:
        return self.subqueries[0].subject if self.subqueries else None


_DEFINE = [
    re.compile(r'define[s]?\s+"([^"]+)"', re.IGNORECASE),
    re.compile(r'"([^"]+)"\s+mean', re.IGNORECASE),
    re.compile(r'definition of\s+"?([^"?]+?)"?(?:\s+in\b|\?|$)', re.IGNORECASE),
]
_NUMERIC_CUE = re.compile(
    r"\b(how (?:many|long|much|soon|old)|percentage|rate|fee|charge|age|period|amount|load|"
    r"minimum|maximum|birthday|days|years|cost|penalty|deadline)\b",
    re.IGNORECASE,
)


def definition_term(text: str) -> str | None:
    for pattern in _DEFINE:
        if m := pattern.search(text):
            return m.group(1).strip()
    return None


def term_group(term: str) -> set[str]:
    return {term} | {stem(s) for s in SYNONYMS.get(term, set())}


def attribute_terms(text: str, lexicon: EntityLexicon) -> list[str]:
    stripped = lexicon.strip_mentions(text)
    seen: dict[str, None] = {}
    for t in content_terms(stripped):
        if t not in FRAME_WORDS and t not in STOPWORDS:
            seen.setdefault(t, None)
    return list(seen)


def extract_slots(text: str) -> dict[str, int]:
    slots: dict[str, int] = {}
    norm = normalize_numbers(text)
    if m := _YEAR.search(norm):
        slots["year"] = int(m.group(1))
    elif m := _ORD_YEAR.search(norm):
        slots["year"] = ORDINALS[m.group(1).lower()]
    if m := _AGE.search(norm):
        slots["age"] = int(m.group(1) or m.group(2))
    return slots


def expand(text: str) -> str:
    low = text.lower()
    extra = [exp for trigger, exp in EXPANSIONS.items() if trigger in low]
    return " ".join([text, *extra])


def _subject(mentions: list[Mention]) -> Mention | None:
    for kinds in (("product", "document", "jurisdiction"), ("insurer",)):
        for m in mentions:
            if m.entity.kind in kinds:
                return m
    return None


def _make_sub(text: str, subject: Mention | None, lexicon: EntityLexicon) -> SubQuery:
    stripped = lexicon.strip_mentions(text)
    prefix = f"{subject.entity.name} " if subject else ""
    return SubQuery(
        text=text,
        retrieval_text=expand(prefix + stripped),
        terms=attribute_terms(text, lexicon),
        subject=subject,
        slots=extract_slots(text),
    )


def analyze(question: str, lexicon: EntityLexicon) -> QueryAnalysis:
    q = " ".join(question.split())
    # Multi-sentence input ("I am ... . What is ...?"): analyse the last question sentence only,
    # so personal preambles do not become attribute terms.
    sentences = split_sentences(q)
    asks = [s for s in sentences if s.endswith("?")]
    if len(sentences) > 1 and asks:
        q = asks[-1]
    premise: str | None = None
    main = q
    if m := _PREMISE.match(q):
        premise, main = m.group(2).strip(), m.group(3).strip()
        main = main[0].upper() + main[1:]
    mentions = lexicon.find(q)
    main_mentions = lexicon.find(main)
    subject = _subject(main_mentions) or _subject(mentions)
    out_of_scope = bool(_ADVICE.search(q))

    distinct: list[Mention] = []
    for mm in main_mentions:
        if mm.entity.kind in ("product", "document", "jurisdiction") and all(
            mm.entity.entity_id != d.entity.entity_id for d in distinct
        ):
            distinct.append(mm)
    if len(distinct) >= 2:
        attr = lexicon.strip_mentions(main)
        subs = [_make_sub(f"{d.surface} {attr}", d, lexicon) for d in distinct]
        for s in subs:
            s.text = main
            s.terms = attribute_terms(main, lexicon)
        kind = "comparison"
    else:
        parts = [p.strip(" ,?") for p in _CONJ_SPLIT.split(main) if p and p.strip(" ,?")]
        parts = [p for p in parts if attribute_terms(p, lexicon)]
        if len(parts) >= 2:
            subs = [_make_sub(p, _subject(lexicon.find(p)) or subject, lexicon) for p in parts]
            kind = "conjunction"
        else:
            subs = [_make_sub(main, subject, lexicon)]
            kind = "single"
    question_slots = extract_slots(main)
    define = definition_term(main)
    for s in subs:
        s.define = define
        s.expects_number = define is None and bool(_NUMERIC_CUE.search(s.text))
        s.slots = {**question_slots, **s.slots}
        if "age" in s.slots:  # the age is matched against row ranges, not as a literal term
            s.terms = [t for t in s.terms if t != str(s.slots["age"])]
    return QueryAnalysis(q, main, premise, out_of_scope, mentions, subs, kind)
