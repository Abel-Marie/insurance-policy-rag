# Design: Source-Citing RAG over Insurance Policy Documents

## Problem

Questions about annuity and life-insurance contracts ("what surrender charge applies in contract
year 3?", "how long is the contestability period?", "does this replacement meet the state's free
look minimum?") are answered from long, table-heavy documents: SEC Form N-4 / N-6 prospectuses,
specimen contracts, buyer's guides and state regulations. A wrong number is worse than no answer:
an unsupported "there is no surrender charge in year 3" can cost a customer thousands of dollars.

The system must therefore:

1. answer with **sentence-level citations** (document ID, section path, form number, page and the
   quoted span) so every statement can be checked in seconds;
2. **abstain** when the documents do not support an answer, instead of guessing;
3. **correct false premises** embedded in a question, citing the contradicting evidence;
4. **decline personalised financial advice**, which is outside what a document assistant may give;
5. prove all of the above with a held-out evaluation that runs in CI on every change.

## Users

| User | Need |
|---|---|
| Contact-centre / service representative | Fast, cited answers about a specific contract's terms |
| Compliance / product reviewer | Cross-document comparisons (product vs. state minimums) with page references |
| Engineering / ML team | A reproducible regression gate for faithfulness and abstention |

## Non-goals

- No personalised recommendations or suitability determinations (explicitly declined).
- No claims adjudication, underwriting, or pricing.
- No real customer data. The audit log is designed for production but the repo only ever sees
  synthetic queries.
- No production deployment from this repo: Terraform is provided and validated, never applied.

## Corpus

**The corpus is synthetic.** `insurance_policy_rag.ingest.corpus_builder` deterministically renders
35 documents (117 pages) from a seed:

| Family | Docs | Format | Modelled on |
|---|---|---|---|
| Variable annuity prospectus | 8 | PDF | SEC Form N-4: fee table, surrender schedule, rider charges, GLWB withdrawal table |
| Variable universal life prospectus | 4 | PDF | SEC Form N-6: surrender charge per $1,000, grace period, no-lapse guarantee, loans |
| Fixed deferred annuity specimen contract | 6 | PDF | Contract data page, withdrawal-charge schedule, MVA, waivers |
| Life insurance specimen policy (term / whole / UL) | 7 | PDF | Grace, contestability, suicide, reinstatement, conversion, loans, accelerated benefits |
| Buyer's guide | 3 | Markdown | NAIC-style consumer guides (glossary, free look, fee explanations) |
| State replacement / free look regulation | 4 | Markdown | Replacement model regulation (fictional jurisdictions) |
| Rider supplement | 3 | Markdown | Prospectus supplements |

Every insurer, product, regulator and jurisdiction is invented. PDFs are produced with PyMuPDF and
their tables are drawn as ruled vector graphics, so the parser has to *detect* tables rather than
read them from a side channel. `corpus/manifest.yaml` records document metadata and the SHA-256
of every generated file; `make data` regenerates the corpus and fails if any checksum differs.
`scripts/fetch_public_sources.py` is a (not executed) fetcher for public SEC EDGAR / NAIC
documents, for anyone who wants to run the pipeline on real filings.

The builder also writes `data/corpus/ground_truth.json`: every fact (e.g. *surrender charge in
contract year 3 = 6%*) with the section path and page where it was rendered. Only the golden-set
builder and the graders read it; the retrieval and generation pipeline never does.

## Architecture

```
corpus (PDF / Markdown)
  → parser: PyMuPDF text + font-size headings + find_tables() → Markdown tables; page + section path
  → chunker: section-aware parent/child (tables kept whole)   | ablation: naive fixed-size windows
  → index: BM25 + dense embeddings (in-process)               | adapters: Qdrant, Azure AI Search, pgvector
question
  → scope guard (financial-advice requests are declined)
  → query rewrite (insurance synonyms) + decomposition (comparisons, conjunctions, premises)
  → hybrid retrieve top 50 (BM25 + dense, Reciprocal Rank Fusion) → rerank to top 8 children
  → parents (whole sections) to the generator
  → generator: per-sentence structured citations              | providers: local_grounded (default),
                                                                anthropic_direct, azure_openai, bedrock_claude
  → verifier: sentence → atomic claims → entailment vs cited span; false-premise check
  → abstention gate (dev-tuned threshold) → answer with citations or clean abstention
  → PII-redacted audit log
```

### Offline substitutions (stated plainly)

The default configuration runs without network access or model downloads. Where the target
architecture names a model, the repository ships a deterministic substitute and keeps the model
path as an optional adapter:

| Target component | Default offline implementation | Optional adapter |
|---|---|---|
| Dense embeddings | Hashed word + character n-gram TF-IDF projected with truncated SVD (LSA) | `sentence-transformers` embedder (`neural` extra) |
| Cross-encoder reranker | Feature-based lexical reranker (BM25, dense cosine, entity, section-title and table-row slot features) | `sentence-transformers` CrossEncoder |
| NLI entailment | Rule-based lexical entailment scorer (entity consistency, numeric agreement, content-word coverage against the cited span) — *not* an NLI model | NLI cross-encoder; cross-family LLM judge fallback |
| LLM generator | `local_grounded`: deterministic extractive citation synthesizer | Anthropic, Azure OpenAI, Bedrock Claude |
| Vector database | In-process index (NumPy) | Qdrant, Azure AI Search, pgvector |
| Presidio PII redaction | Regex/checksum recognisers | Presidio analyzer (`presidio` not installed by default) |

Numbers reported in this repository are produced by the offline defaults. Live-provider adapters
are implemented and unit-tested with mocked clients, but **not benchmarked** here.

### Verification and abstention (as built)

1. **Scope guard** — regex patterns for personalised-advice requests ("should I …", "is it a good
   time to …", "which annuity should I buy …") return a fixed decline message.
2. **Claim verification** — each answer sentence is split into claims (`verify/claim_splitter.py`)
   and scored against the passage it cites (`verify/nli_verifier.py`). A sentence with any
   unsupported claim is removed; its claims stay in the response for auditing.
3. **False-premise check** (`verify/premise.py`) — the premise clause is retrieved on its own; the
   asserted value (a number, or zero for "no …" claims) is compared with the best-aligned evidence
   units. Supported if any of the top five units states the asserted value, contradicted
   otherwise, unverifiable when nothing aligns. Contradictions become a cited correction.
4. **Gate** (`verify/abstention.py`) — confidence is the minimum, over the question's sub-queries,
   of the IDF-weighted alignment between the sub-query's attribute terms and the full evidence
   unit (row + header, or sentence) behind the verified sentences. Below the threshold the answer
   is withheld; a premise correction is still returned. The threshold maximises abstention F1 on
   dev (ties → highest coverage) and is stored in `evals/results/abstention_threshold.json`.

### Code layout note

Evaluation code lives in the package (`insurance_policy_rag/evals/`) so it is importable and
tested; the top-level `evals/` directory holds the golden set, `thresholds.yaml` and results.

## Evaluation plan

- **Golden set:** 200 questions generated from the ground-truth facts and stratified across eight
  categories — single fact (40), numeric/table (30), definitions (15), multi-hop within a document
  (25), cross-document comparison (20), unanswerable traps (40), false-premise traps (20),
  out-of-scope advice requests (10). Split 100 dev / 100 test, stratified by category. Every
  answerable question carries gold doc / section / page anchors and key facts.
- **Sanity checks:** an oracle run (gold evidence handed to the generator) bounds what retrieval
  errors cost; a null run (no context) must abstain on everything.
- **Retrieval ablations:** BM25 vs dense vs hybrid vs hybrid + rerank (fact recall@8, section
  recall, page hit, MRR); naive vs section-aware chunking on table questions.
- **Faithfulness:** claim-level unsupported rate judged against builder ground truth (not against
  the system's own verifier), with verification OFF vs ON.
- **Abstention:** precision/recall of abstaining on should-abstain questions; false-premise
  correction rate; coverage-vs-error curve while sweeping the abstention threshold.
- **Threshold discipline:** the abstention threshold is tuned on dev only and reported on test.
- **CI gate:** `evals/thresholds.yaml` holds minimum/maximum metric values; the gate test fails
  the build on regression.

## Risks

| Risk | Mitigation |
|---|---|
| Synthetic corpus is cleaner than real filings | Tables are real PDF vector tables that must be detected; real-filing fetcher provided; limitation stated in README |
| Golden set is template-generated, so dev and test share phrasing families | Threshold tuning limited to one scalar; failure cases reported per category |
| Lexical verifier misses paraphrased contradictions an NLI model would catch | Perturbation stress test of the verifier; NLI and LLM-judge adapters behind the same interface |
| Grader shares the lexical paradigm with the verifier | Grader judges against builder ground truth instead of retrieved text; oracle/null checks; manual failure review |
| Cloud adapters drift from vendor SDKs | Thin adapters with mocked-client contract tests; not claimed as benchmarked |
