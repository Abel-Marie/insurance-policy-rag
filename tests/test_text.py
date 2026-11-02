from __future__ import annotations

from insurance_policy_rag.text import (
    content_terms,
    extract_numbers,
    normalize_numbers,
    split_sentences,
    stem,
    tokenize,
)


def test_number_normalisation() -> None:
    assert normalize_numbers("within two (2) years") == "within 2 years"
    assert normalize_numbers("seven Contract Years") == "7 Contract Years"
    assert extract_numbers("a fee of $1,000.50 and 6% after 59½") == [1000.5, 6.0, 59.5]
    assert extract_numbers("two (2) years") == [2.0]


def test_tokenize_and_stem() -> None:
    assert tokenize("Surrender Charge: 6% in year 3 ($1,000)") == [
        "surrender",
        "charge",
        "6",
        "in",
        "year",
        "3",
        "1000",
    ]
    assert stem("charges") == stem("charge") == "charge"
    assert stem("policies") == "policy"
    assert content_terms("What is the grace period?") == ["grace", "period"]


def test_sentence_split_keeps_amounts_and_abbreviations() -> None:
    text = "The fee is $1,000.00 per year. Riders, e.g. the GLWB, cost more. Section 4 applies."
    assert split_sentences(text) == [
        "The fee is $1,000.00 per year.",
        "Riders, e.g. the GLWB, cost more.",
        "Section 4 applies.",
    ]
