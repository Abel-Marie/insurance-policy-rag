"""Shared text utilities: tokenisation, light stemming, number normalisation, sentence splitting."""

from __future__ import annotations

import re
from functools import lru_cache

STOPWORDS = frozenset(
    """a an the and or of to in on for by with from at as is are was were be been being it its this
    that these those which what who whom whose when where why how do does did can could may might
    shall should will would must has have had having not no nor than then there their them they
    you your yours we our us i me my he she his her if any all each per such into upon about over
    under after before during within without also only other some more most so very just own same
    both either neither between up down out off again further once here s t""".split()
)
# Words that carry no retrieval signal in questions about policy documents.
QUESTION_WORDS = frozenset(
    """please tell explain describe according document documents prospectus specimen apply applies
    applied say says state states stated much many long give given""".split()
)

NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
}
ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}
_PAREN_NUM = re.compile(r"\b([a-z]+)\s*\((\d+)\)", re.IGNORECASE)
_NUM_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)
_TOKEN = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?|[a-z]+(?:'[a-z]+)?", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])\$?(\d[\d,]*(?:\.\d+)?)(½)?(%)?")


def normalize_numbers(text: str) -> str:
    """``two (2) years`` -> ``2 years``; ``seven`` -> ``7``; ``59½`` kept."""

    def paren(m: re.Match[str]) -> str:
        word = m.group(1).lower()
        if word in NUMBER_WORDS and NUMBER_WORDS[word] == int(m.group(2)):
            return m.group(2)
        return m.group(0)

    text = _PAREN_NUM.sub(paren, text)
    return _NUM_WORD.sub(lambda m: str(NUMBER_WORDS[m.group(1).lower()]), text)


@lru_cache(maxsize=65536)
def stem(word: str) -> str:
    """Very light suffix stripping (plural, -ing, -ed); enough to align 'charges'/'charge'."""
    w = word
    if len(w) <= 3 or w[0].isdigit():
        return w
    for suffix, repl in (
        ("ements", ""),
        ("ement", ""),
        ("ies", "y"),
        ("sses", "ss"),
        ("ing", ""),
        ("ed", ""),
        ("es", "e"),
    ):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)] + repl
            break
    else:
        if w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
    return w


def canonical_number(tok: str) -> str:
    raw = tok.replace("$", "").replace(",", "").rstrip("%")
    try:
        value = float(raw)
    except ValueError:
        return raw
    return str(int(value)) if value == int(value) else f"{value:g}"


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens and canonical numbers (``$1,000`` -> ``1000``, ``6%`` -> ``6``)."""
    out = []
    for tok in _TOKEN.findall(normalize_numbers(text)):
        if tok[0].isdigit() or tok[0] == "$":
            out.append(canonical_number(tok))
        else:
            out.append(tok.lower())
    return out


def content_terms(text: str, extra_stop: frozenset[str] = frozenset()) -> list[str]:
    """Stemmed tokens without stopwords (numbers are kept)."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS and t not in extra_stop]


def extract_numbers(text: str) -> list[float]:
    """Numbers mentioned in ``text`` after number-word normalisation."""
    values = []
    for m in _NUMBER.finditer(normalize_numbers(text)):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if m.group(2):
            v += 0.5
        values.append(v)
    return values


_ABBREV = ("e.g.", "i.e.", "No.", "Inc.", "Co.", "St.", "vs.")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"(\$0-9])")


def _is_run_in_heading(sentence: str) -> bool:
    """'No-Lapse Guarantee.' / 'Nursing Home Waiver.' — short title-case lead-ins."""
    words = sentence.rstrip(".").split()
    return 0 < len(words) <= 4 and all(w[:1].isupper() for w in words)


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    protected = text
    for i, abbr in enumerate(_ABBREV):
        protected = protected.replace(abbr, f"\x00{i}\x00")
    parts = _SENT_SPLIT.split(protected)
    out: list[str] = []
    carry = ""
    for n, part in enumerate(parts):
        for i, abbr in enumerate(_ABBREV):
            part = part.replace(f"\x00{i}\x00", abbr)
        part = part.strip()
        if not part:
            continue
        if carry:
            part = f"{carry} {part}"
            carry = ""
        if n < len(parts) - 1 and _is_run_in_heading(part):
            carry = part
            continue
        out.append(part)
    if carry:
        out.append(carry)
    return out


def word_count(text: str) -> int:
    return len(text.split())


_RANGE = re.compile(r"^(\d+)\s*(?:-|–|to)\s*(\d+)$")
_OPEN = re.compile(r"^(\d+)\s*(?:and (?:later|older|over|after|above)|\+)$")


def label_matches(label: str, value: int) -> bool | None:
    """Does a table row label ("3", "65-69", "8 and later") cover ``value``? None if the label is
    not numeric."""
    s = label.strip().lower()
    if s.isdigit():
        return int(s) == value
    if m := _RANGE.match(s):
        return int(m.group(1)) <= value <= int(m.group(2))
    if m := _OPEN.match(s):
        return value >= int(m.group(1))
    return None
