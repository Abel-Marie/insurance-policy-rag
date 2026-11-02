# Changelog

All notable changes to this project are documented here. Metrics are from `evals/results/` on the
synthetic corpus.

## [1.0.0] — 2026-11-02

### Added
- Claim-level verification: sentence-to-claim splitter and a rule-based lexical entailment scorer
  (entity consistency, numeric agreement, content coverage, polarity); NLI cross-encoder and
  cross-family LLM-judge fallback adapters behind the same interface (not run).
- False-premise detection and cited correction.
- Abstention gate with confidence from question/evidence alignment; threshold 0.42 tuned on dev
  only (`evals/results/abstention_threshold.json`).
- Providers: `anthropic_direct` (default model `claude-sonnet-5-5`, server-side refusal
  fallbacks), `azure_openai`, `bedrock_claude`; shared prompt and citation mapper. Vector stores:
  Qdrant, Azure AI Search, pgvector. All tested with mocked clients; none benchmarked.
- Terraform for Azure (OpenAI, AI Search, Container Apps, Key Vault) and AWS (Bedrock
  permissions, RDS PostgreSQL + pgvector, Secrets Manager), checked by a CI job, never applied.
- PII-redacted JSONL audit log (regex/Luhn recognisers; Presidio adapter).
- FastAPI service, Streamlit citation inspector, CI regression gate (`evals/thresholds.yaml`).
- Evaluation: verification OFF/ON component ablation, coverage-vs-error curves, verifier
  perturbation stress test, warmed-up latency benchmark.

### Results (test, verification OFF → ON)
- Abstention recall 0.24 → 0.64; abstention precision 1.00 → 0.73.
- False-premise correction 0.00 → 0.80 (no false alarms on 7 true-premise questions).
- Error rate among answered questions 0.319 → 0.128; coverage 0.94 → 0.78.
- Answer accuracy on answerable questions 0.985 → 0.923; unsupported claims 1/128 → 0/113.
- Verifier stress test: 97.7% of number changes, 100% of product swaps and 92.1% of inserted
  negations rejected; 0 false alarms on 98 true claims.

## [0.1.0] — 2026-11-02

### Added
- Deterministic synthetic corpus builder: 35 documents (25 PDF, 10 Markdown, 117 pages) with
  invented insurers, products and jurisdictions; `corpus/manifest.yaml` with SHA-256 checksums;
  ground-truth facts with page and section anchors.
- PyMuPDF parser with ruled-table detection and table-to-Markdown conversion, heading-based
  section paths, header/footer removal and footer form-number extraction.
- Section-aware parent-child chunker (tables kept whole) and a naive fixed-size chunker for
  ablation.
- Hybrid retrieval: BM25 + hashed n-gram LSA embeddings fused with Reciprocal Rank Fusion, query
  rewriting and decomposition, feature-based reranker; in-process vector store.
- `local_grounded` extractive citation synthesizer with sentence-level structured citations.
- 200-question golden set (100 dev / 100 test, 8 categories), ground-truth graders, oracle and
  null sanity checks, retrieval and chunking ablations.

### Results (test)
- Answer accuracy on answerable questions 0.985; citation doc precision 1.000.
- Abstention recall 0.24 and false-premise correction 0.00 without verification.
- Hybrid + rerank: fact recall@8 1.000, MRR@8 0.915 (BM25 alone 0.977 / 0.827).
- Section-aware vs naive chunking: table-question accuracy 1.000 vs 0.867.
