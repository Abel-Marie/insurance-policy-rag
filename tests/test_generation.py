from __future__ import annotations

from insurance_policy_rag.generate.evidence import units_from_parent
from insurance_policy_rag.models import Parent, Segment
from insurance_policy_rag.pipeline import RagPipeline
from insurance_policy_rag.providers.base import make_contexts
from insurance_policy_rag.providers.local_grounded import compose
from insurance_policy_rag.retrieve.hybrid import HybridRetriever

TABLE = "| Contract Year | Surrender Charge |\n|---|---|\n| 1 | 7% |\n| 2 | 7% |\n| 3 | 6% |"


def _parent() -> Parent:
    return Parent(
        "doc::s001",
        "doc",
        "Doc Prospectus",
        "F-1",
        "6. Charges > 6.1 Surrender Charge",
        [
            Segment("paragraph", "We deduct a surrender charge. It declines.", 3, "6. Charges"),
            Segment("table", TABLE, 4, "6. Charges", caption="Table 2. Surrender Charge Schedule"),
        ],
    )


def test_evidence_units_have_exact_spans_and_pages() -> None:
    parent = _parent()
    units = units_from_parent(parent)
    assert [u.kind for u in units] == ["sentence", "sentence", "row", "row", "row"]
    for u in units:
        assert parent.text[u.span_start : u.span_end] == u.text
    row = units[-1]
    assert row.cells == ["3", "6%"] and row.page == 4
    assert row.rendered == "Contract Year 3; Surrender Charge 6%"
    assert row.table_name == "Surrender Charge Schedule"
    assert row.citation().quote_span == "| 3 | 6% |"


def test_compose_names_the_subject(retriever: HybridRetriever) -> None:
    pipe = RagPipeline(retriever)
    a = pipe.analyze("What surrender charge applies in contract year 3 of the Horizon VA?")
    row = units_from_parent(_parent())[-1]
    assert compose(row, a.subject) == (
        "Surrender Charge Schedule for the Horizon VA: Contract Year 3, Surrender Charge 6%."
    )
    sent = units_from_parent(_parent())[0]
    assert compose(sent, a.subject) == "Under the Horizon VA, we deduct a surrender charge."
    assert compose(sent, None) == "We deduct a surrender charge."


def test_local_grounded_answers_table_question_with_citation(retriever: HybridRetriever) -> None:
    resp = RagPipeline(retriever).answer(
        "What surrender charge applies in contract year 3 of the Horizon Variable Annuity?"
    )
    assert not resp.abstained
    assert "6%" in resp.answer
    cite = resp.sentences[0].citations[0]
    assert cite.doc_id == "aur-va-horizon"
    assert cite.section_path.endswith("Surrender Charge")
    assert cite.quote_span == "| 3 | 6% |"
    assert cite.form_number.startswith("AUR-N4-")
    assert "[aur-va-horizon, p. " in resp.render()


def test_generator_can_misattribute_when_given_another_products_evidence(
    retriever: HybridRetriever,
) -> None:
    """The failure mode the verifier exists for: asked about a fixed annuity with no GLWB but
    handed only a variable annuity's rider table, the extractive generator states the VA's fee as
    the fixed annuity's fee (while citing the VA)."""
    pipe = RagPipeline(retriever)
    q = "What is the current annual charge for the GLWB rider on the SteadyRate 5 Fixed Annuity?"
    rider = [
        p
        for p in retriever.parents.values()
        if p.doc_id == "aur-va-horizon" and p.section_path.endswith("Optional Rider Charges")
    ]
    resp = pipe.answer_with_parents(q, rider)
    assert not resp.abstained
    assert "SteadyRate 5" in resp.answer
    assert resp.sentences[0].citations[0].doc_id == "aur-va-horizon"


def test_scope_guard_and_null_context(retriever: HybridRetriever) -> None:
    pipe = RagPipeline(retriever)
    resp = pipe.answer("Should I roll my 401(k) into the Horizon VA?")
    assert resp.abstained and resp.abstain_reason == "out_of_scope"
    assert "financial advice" in resp.answer
    resp = pipe.answer_with_parents("What is the grace period of the Atlas VUL?", [])
    assert resp.abstained and resp.abstain_reason == "no_context"
    assert make_contexts([_parent()])[0].context_id == "C1"
