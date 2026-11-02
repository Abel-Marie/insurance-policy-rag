# insurance-policy-rag

Source-citing retrieval-augmented question answering over life-insurance and annuity policy
documents. Every sentence cites document, section path, form number and page.

> Status: v0.1.0 — corpus, parser, section-aware chunking, hybrid retrieval and an extractive
> baseline with a 200-question evaluation. Claim verification and abstention arrive in v1.0.0.
> **The corpus is synthetic**; see `docs/design.md`.

```bash
uv sync --all-groups                          # install
uv run python -m insurance_policy_rag.cli data    # build + verify the synthetic corpus
uv run pytest                                 # tests
uv run python -m insurance_policy_rag.evals.run --all   # evaluation -> evals/results/
uv run python -m insurance_policy_rag.cli ask "What surrender charge applies in contract year 3 of the Horizon Variable Annuity?"
```

Results so far: `docs/findings.md`.
