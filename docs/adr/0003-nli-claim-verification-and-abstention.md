# ADR 0003: Claim-level entailment verification, false-premise checks and calibrated abstention

- Status: accepted
- Date: 2026-11-02

## Context

Retrieval-augmented generators produce fluent sentences that are often only partly supported by
the passage they cite. The most damaging pattern in this domain is *misattribution*: a value that
is correct for one product (or one contract year) presented as the value for another. Questions
also arrive with false premises ("since there is no surrender charge in year 3…") that a generator
tends to accept.

## Decision

- **Claim splitting:** every answer sentence is split into atomic claims (clauses joined by
  semicolons or coordinating conjunctions, parentheticals, multi-cell table statements).
- **Entailment scoring:** each claim is scored against the quote span and chunk it cites. The
  offline scorer is rule-based and lexical: (1) entity consistency — products, insurers and
  jurisdictions named in the claim must match the cited document; (2) numeric agreement — every
  number in the claim must occur in one evidence unit (sentence or table row) of the cited text;
  (3) content-word coverage of that unit. It is called a *lexical entailment scorer* in code and
  docs; an NLI cross-encoder and a cross-family LLM judge (used only for borderline scores, and
  only when credentials exist) implement the same interface.
- **Pruning:** sentences with an unsupported claim are removed.
- **False premises:** premise clauses ("since…", "given that…", "because…") are extracted,
  retrieved and checked like claims. A contradicted premise produces an explicit, cited
  correction; an unverifiable premise is ignored.
- **Abstention:** if no supported sentence remains, or answer confidence (alignment between the
  question's content terms and the supporting evidence) falls below a threshold, the system
  answers exactly: "I cannot verify that from the provided policy documents."
- The threshold is tuned on the **dev** split only and reported on **test**.

## Consequences

- Verification trades coverage for faithfulness; the coverage-vs-error curve makes the trade
  visible and the operating point explicit.
- A lexical scorer cannot judge paraphrase or negation scope the way an NLI model can. Its
  detection rate is measured with a perturbation stress test, and the limitation is documented.
- Verification adds latency proportional to the number of claims; it is cheap offline and adds
  one judge call per borderline claim with a live judge.
