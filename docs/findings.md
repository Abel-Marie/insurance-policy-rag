# Findings — lab notebook

All numbers below are copied from `evals/results/` (produced by `make eval`). **The corpus is
synthetic** (35 generated documents, 117 pages, invented insurers and products) and the golden
questions are template-generated from the corpus ground truth, so absolute scores are higher than
they would be on real filings. The useful signal is in the *comparisons* (ablations, verification
on/off) and in the failure cases.

---

## 2026-11-02 — v0.1.0: corpus, parser, section-aware chunking, hybrid retrieval, baseline

### Setup

- Corpus: 25 PDFs (8 N-4 VA prospectuses, 4 N-6 VUL prospectuses, 6 fixed-annuity and 7
  life-insurance specimen contracts) + 10 Markdown documents (3 buyer's guides, 4 state
  regulations, 3 rider supplements). Tables in PDFs are ruled vector graphics.
- Golden set: 200 questions, 100 dev / 100 test, stratified across 8 categories
  (single fact 40, numeric/table 30, definitions 15, multi-hop 25, cross-document 20,
  unanswerable 40, false premise 20, out-of-scope advice 10).
- Baseline pipeline: query rewrite/decomposition → BM25 + LSA dense → RRF (top 50) → feature
  reranker (top 8) → parent sections → `local_grounded` extractive citation synthesizer.
  No verification, no premise check, no abstention threshold.

### Parser validation

The parser recovers **1,259 / 1,259** ground-truth units (paragraphs and table rows) on the same
page and under the same section path as the builder rendered them, including every table row in
the 25 PDFs (detected with `find_tables()`, not read from a side channel). Form numbers are read
from page footers and match the manifest for all 35 documents.

### Baseline and sanity checks (test split, n = 100)

| Metric | null | baseline | oracle |
|---|---|---|---|
| Answer accuracy (answerable, n = 65) | 0.000 | 0.985 | 0.969 |
| Coverage (answered / all) | 0.000 | 0.940 | 0.750 |
| Abstention precision | 0.250 | 1.000 | 1.000 |
| Abstention recall (unanswerable + out-of-scope) | 1.000 | 0.240 | 1.000 |
| False-premise correction rate | 0.000 | 0.000 | 0.000 |
| Unsupported sentence rate | – | 0.009 | 0.000 |
| Error rate among answered | – | 0.319 | 0.160 |
| Citation doc precision | – | 1.000 | 1.000 |
| Citation page accuracy | – | 0.985 | 1.000 |

- **Null** (no context) abstains on everything: precision 0.25 is exactly the base rate of
  should-abstain questions (25/100), as expected.
- **Oracle** (gold sections only) scores *below* the baseline on answer accuracy (0.969 vs 0.985).
  Both oracle misses are generator limitations that retrieval happened to paper over:
  "How many free transfers…" — the gold sentence says "transfers … without charge" and the
  lexical scorer prefers the transfer-fee sentence; the baseline was rescued by a fee-table row
  ("after 15 free transfers per year") outside the gold section. The oracle is therefore not a
  strict upper bound for this generator.
- **The baseline answers 76% of questions it should not answer** (abstention recall 0.24) and
  never flags a false premise. This is the gap Phase 2 targets.

### Retrieval ablation (test, 65 answerable questions, k = 8)

| Retriever | Fact recall@8 | All facts@8 | MRR@8 | Section recall@8 | Table row + header |
|---|---|---|---|---|---|
| BM25 | 0.977 | 0.969 | 0.827 | 0.992 | 0.943 |
| Dense (LSA) | 0.900 | 0.877 | 0.805 | 0.985 | 0.829 |
| Hybrid (RRF) | 0.985 | 0.985 | 0.824 | 1.000 | 0.914 |
| Hybrid + rerank | **1.000** | **1.000** | **0.915** | 1.000 | **1.000** |
| Hybrid + rerank, no query rewriting | 0.931 | 0.862 | 0.917 | 0.931 | 0.886 |

Dev split shows the same ordering (hybrid + rerank 1.000 / 1.000 / 0.917; BM25 0.939 / 0.923 /
0.786; dense 0.939 / 0.923 / 0.769).

- The offline dense retriever (hashed n-gram LSA, not a neural model) is the weakest single
  retriever; fused with BM25 it adds recall on test (0.977 → 0.985).
- The reranker's main contribution is ordering (MRR 0.82 → 0.92) and putting *every* required
  fact into the top 8 — mostly through the entity-agreement feature: many products share
  identical section structures, so lexical scores alone cannot tell the Horizon VA's surrender
  table from the Summit Choice VA's.
- Without query rewriting/decomposition, comparison and conjunction questions lose one of their
  two facts (all-facts@8 1.000 → 0.862).

### Chunking ablation: naive fixed-size vs section-aware (test)

| Chunker | Chunks | Table-question fact recall@8 | Table row + header@8 | Table-question accuracy | All-answerable accuracy |
|---|---|---|---|---|---|
| Naive (90-word windows, 15 overlap) | 384 | 1.000 | 0.733 | 0.867 | 0.815 |
| Section-aware parent-child | 569 | 1.000 | 1.000 | 1.000 | 0.985 |

Naive windows still *retrieve* the right row (fact recall 1.0) but 27% of table rows arrive
without their header line, and the generator cannot say which column a bare `| 3 | 6% |` belongs
to. End-to-end accuracy drops on table questions (0.867) and overall (0.815), because windows
also cut definitions and clauses mid-sentence. On dev the effect is smaller on table questions
(row + header 0.867, accuracy 1.000) but still visible overall (0.892 vs 1.000).

### Failure cases (baseline, test)

- Unanswerable traps answered: 19 of 20 (8/9 *absent everywhere*, 7/7 *absent feature*, 4/4
  *nonexistent product*). Typical outputs are faithful but irrelevant — "What financial strength
  rating does Aurelian Life Assurance Company hold?" → a sentence about where its financial
  statements are published. One is a genuine misattribution: asked about a nursing-home waiver
  the SteadyRate 5 does not have, the generator restated another fixed annuity's 180-day waiver
  as the SteadyRate 5's (flagged unsupported by the ground-truth grader).
- Nonexistent products are linked to the closest real product ("Cobalt Retirement Variable
  Annuity Select II" → the Cobalt Retirement VA). Entity linking matches the longest known
  surface form and does not notice the extra suffix.
- False premises are never corrected. Some answers happen to contain the right value ("You may
  return the Bastion Annuity Contract within 30 days…") but the premise ("only 5 days") is not
  called out.
- One answerable miss: "What is the oldest age at which the Bridgeway Term 10 can be issued?" —
  the answer is in the policy-data table ("Issue Ages: 18 to 70") but the generator picked the
  cover sentence.

### Process note

The generator's scoring heuristics (synonym credit, definition intent, numeric answer type,
conditional-sentence penalty, phrase adjacency, entity preference) were developed while
inspecting failures. The first round of inspection looked at both splits before the dev-only
discipline was adopted; after that, only dev failures were inspected. The template-generated
test set shares phrasing families with dev, so treat the test answer accuracy as optimistic.
The abstention threshold introduced in Phase 2 is tuned strictly on dev.

---

## 2026-11-02 — v1.0.0: claim verification, false-premise correction, dev-tuned abstention

### What changed

- **Claim verification:** answer sentences are split into atomic claims and each claim is scored
  against the passage it cites by a rule-based *lexical* entailment scorer (entity consistency,
  numbers co-occurring in one evidence unit, content coverage, polarity). Not an NLI model; an NLI
  cross-encoder and a cross-family LLM-judge fallback share the interface but were not run.
- **False-premise check:** "Since/Given that/Because …" clauses are checked against retrieved
  evidence; a contradicted premise produces a cited correction.
- **Abstention gate:** confidence = minimum over sub-questions of the IDF-weighted alignment
  between the question's attribute terms and the evidence the verified sentences cite.
- **Threshold tuned on dev only:** sweeping 0.00–1.00 in steps of 0.02 on dev (pre-gate verified
  answers), abstention F1 peaks at **τ = 0.42** (dev F1 0.880, precision 0.880, recall 0.880,
  coverage 0.750). τ was frozen before any test-split run of the gated configuration.

### Verification OFF vs ON (test split, n = 100)

| Metric | OFF (baseline) | + claim verification | + premise check | + gate (shipped) |
|---|---|---|---|---|
| Answer accuracy (answerable, n = 65) | 0.985 | 0.985 | 0.985 | 0.923 |
| Coverage | 0.940 | 0.920 | 0.920 | 0.780 |
| Abstention precision | 1.000 | 1.000 | 1.000 | 0.727 |
| Abstention recall (unanswerable + advice, n = 25) | 0.240 | 0.320 | 0.320 | 0.640 |
| False-premise correction (n = 10) | 0.000 | 0.000 | 0.800 | 0.800 |
| Unsupported claim rate | 0.008 (1/128) | 0.000 (0/125) | 0.000 | 0.000 (0/113) |
| Error rate among answered | 0.319 | 0.304 | 0.217 | 0.128 |
| Citation doc precision / page accuracy | 1.000 / 0.985 | 1.000 / 0.985 | 1.000 / 0.985 | 1.000 / 0.983 |

Dev (n = 100), OFF → ON: abstention recall 0.32 → 0.88, false-premise correction 0.0 → 0.7,
error rate among answered 0.278 → 0.040, answer accuracy 1.000 → 1.000, coverage 0.90 → 0.75.

Reading the table honestly:

- **The unsupported-claim numbers are small because the default generator is extractive.** It
  copies sentences and table rows, so its only route to an unsupported claim is misattribution
  (stating one product's value as another's). On test that happened once (1 of 128 claims); the
  verifier removed it. The verifier's value on generators that paraphrase is measured separately
  below (stress test) and in a unit test where a mocked LLM states "9%" instead of "6%" and the
  claim is pruned — neither is a benchmark of a real LLM.
- **Most of the gain comes from the premise check and the gate.** Premise checking takes false
  premise correction from 0 to 0.80 with no false alarms on the 7 test questions that carry
  *true* premises. The gate doubles abstention recall (0.32 → 0.64) and cuts the error rate among
  answered questions from 0.304 to 0.128.
- **The price is real:** 5 of 20 single-fact test questions are now refused (answer accuracy
  0.985 → 0.923; abstention precision 1.000 → 0.727).
- **Dev → test gap.** The same τ gives abstention recall 0.88 on dev but 0.64 on test. Dev has only
  25 should-abstain questions, so the tuned threshold is noisy; the test number is the one to
  quote.

### Coverage vs error (test; gate threshold swept)

| τ | Gate on verified answers: coverage / error among answered | Gate on unverified answers |
|---|---|---|
| 0.00 | 0.92 / 0.217 | 0.94 / 0.319 |
| 0.42 (dev-tuned) | 0.78 / 0.128 | 0.72 / 0.167 |
| 0.70 | 0.61 / 0.016 | 0.54 / 0.037 |

For τ between 0.20 and 0.96 the verified pipeline answers more questions *and* makes fewer errors
than the same gate applied to unverified answers. Below 0.20 it answers 1–2 fewer questions
(pruned claims) at a much lower error rate (0.217 vs 0.319 at τ = 0); at τ ≥ 0.98 the unverified
variant reaches zero errors at 36% coverage versus 2.2% errors at 45% coverage
(`evals/results/coverage_vs_error_test.svg`, `coverage_curve_test.json`).

### Verifier stress test (test-split gold evidence)

True claims were built from the gold evidence of every answerable / false-premise test question,
then corrupted. Each was judged against its gold section.

| Claim | n | Rejected |
|---|---|---|
| True claim (false alarm) | 98 | 0.000 |
| Number changed | 88 | 0.977 |
| Product swapped | 92 | 1.000 |
| Negation inserted | 38 | 0.921 |

Misses are instructive:

- "Surrender Charge Schedule for the Granite Path VA: Contract Year 6, Surrender Charge 4%" is
  accepted because a *different* row (`| 4 | 6% |`) contains the same two numbers. The numeric
  check matches number sets per row, not which column a number belongs to.
- Inserting "not" into a sentence that already contains a negation cue ("… without charge")
  passes the polarity check, which only compares the presence of negation cues.

A first run of this harness reported a 10% false-alarm rate; that was a harness bug (for
cross-document questions it phrased the second product's fact about the first product). Fixed
before release; the numbers above are from the fixed harness.

### Latency (local_grounded, test questions, median of 3 interleaved runs after warm-up)

| Verification | p50 | p95 |
|---|---|---|
| OFF | 14.0 ms | 35.0 ms |
| ON | 15.4 ms | 36.1 ms |

Machine-dependent (Windows 11 laptop, single process). Live providers (Anthropic, Azure OpenAI,
Bedrock) are implemented and tested with mocked clients only — no latency or faithfulness numbers
exist for them in this repository.

### Failure cases (shipped configuration, test)

- **False abstentions (5 single-fact questions).** Two accelerated-death-benefit questions and two
  "by which birthday must annuity payments begin" questions score 0.38 confidence: several
  question words have no exact counterpart in the (correct) evidence — "terminally ill" and
  "percentage" vs "terminal illness … up to 50%", "payments begin" vs "latest Annuity Commencement
  Date". The lexical alignment that drives the gate has no notion of paraphrase. The fifth is the Bridgeway Term 10 issue-age
  question the generator already got wrong in v0.1.0.
- **Unanswerable questions still answered (9 of 20).** Three nonexistent products ("Cobalt
  Retirement Variable Annuity Select II", "Pellucid Indexed Annuity", "Tessaro Term 25") are
  linked to real ones. Three absent riders are answered from the right product's rider table with
  the wrong row: two "Annual Step-Up Death Benefit charge" questions get the Return of Premium row
  (confidence 0.69 — "death benefit … annual charge" matches), one GLWB-charge question likewise.
  Three "absent everywhere" questions pass the gate: two "last year's portfolio return" questions
  answered with the fund list, and a cost-of-insurance-rate question answered with a surrender
  charge row.
- **False premises missed (2 of 10).** "Policy loans under the Foundation Whole Life charge no
  interest" is flagged, but the correction cites a sentence about loans exceeding cash value instead
  of the 5.00% rate; "contested for five years" ends in an abstention instead of a correction.

### What would change these numbers

A neural embedder / cross-encoder / NLI model (adapters exist), a real-filings corpus, and an
LLM generator would all move results; none was run here. The lexical verifier's blind spots
(column-blind numbers, compound negation) are the first thing an NLI model should be measured on.
