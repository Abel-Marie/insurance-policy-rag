# ADR 0002: Sentence-level structured citations are part of the answer schema

- Status: accepted
- Date: 2026-11-02

## Context

Answer-level source lists ("Sources: doc A, doc B") do not let a reviewer check *which* statement
came from where, and they hide misattribution — a fee from one product presented as another
product's fee. Reviewers of insurance answers need to jump to the exact page and row.

## Decision

- The answer schema (`generate/schema.py`) is a list of sentences. Each sentence carries one or
  more structured citations: `doc_id`, `form_number`, `page`, `section_path`, `chunk_id` and
  `quote_span` (the verbatim supporting text) with character offsets into the cited chunk.
- LLM providers are prompted to return JSON that references context passages by ID; the
  `citation_mapper` resolves those IDs to structured citations and rejects IDs that were not in
  the context. A sentence without a resolvable citation is treated as unsupported.
- The default `local_grounded` provider produces the same schema deterministically.
- The verifier checks each sentence's claims against the cited span (ADR 0003), and the graders
  score citation precision at document and page level.

## Consequences

- Every displayed sentence is clickable in the UI and checkable in the audit log.
- Free-text answers from providers that ignore the schema are rejected rather than shown.
- The schema is stricter than many chat UIs need; the API exposes a flattened text view as well.
