# ADR 0001: Chunk by document structure and keep tables whole (parent-child retrieval)

- Status: accepted
- Date: 2026-11-02

## Context

Policy documents are organised as numbered sections ("5.1 Surrender Charge") and carry most of
their numbers in tables: surrender-charge schedules, rider charges, lifetime withdrawal
percentages, contract data pages. A fixed-size window chunker cuts tables mid-row, separating a
row such as `| 3 | 6% |` from its header (`Contract Year | Surrender Charge`) and from the section
heading that says which product and which charge the table describes. Retrieval then has to match
"surrender charge in contract year 3" against a chunk that contains neither phrase.

## Decision

- The parser emits blocks (heading, paragraph, table) with the page number and the full section
  path (`5. Charges and Deductions > 5.1 Surrender Charge`). PDF tables are detected with
  PyMuPDF `find_tables()` and converted to Markdown; Markdown tables pass through unchanged.
- **Child chunks** (the retrieval unit) never cross a section boundary. Paragraphs are packed up
  to a word budget; every table is one child, kept whole together with its caption.
- Every child is indexed with a contextual header: document title and section path.
- **Parent chunks** are whole sections. Retrieval scores children; the generator receives the
  parent sections of the top children, so it sees the table together with the surrounding text
  (free withdrawal rules, waivers).
- A naive fixed-size chunker (word windows with overlap, document title prefix only) is kept as an
  ablation baseline and evaluated on the table-question subset.

## Consequences

- Table lookups retrieve the complete schedule with its header; the generator can align the
  question's slot (contract year, age band) with a row.
- Citations can name the section path and the page of the specific row or sentence.
- Children vary in size (a ten-row fund table is one child). Parents can be long for big sections;
  the generator only sees the top few.
- The benefit is measured, not assumed: `docs/findings.md` reports naive vs section-aware results
  on table questions.
