# Changelog

All notable changes to this project are documented here. Metrics are from `evals/results/` on the
synthetic corpus.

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
