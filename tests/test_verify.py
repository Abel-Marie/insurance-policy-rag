from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from insurance_policy_rag.evals.golden import load_golden
from insurance_policy_rag.evals.verifier_stress import negate, perturb_number, run_verifier_stress
from insurance_policy_rag.generate.schema import (
    CORRECTION_PREFIX,
    AnswerSentence,
    Citation,
    PipelineResponse,
)
from insurance_policy_rag.models import Parent
from insurance_policy_rag.pipeline import RagPipeline
from insurance_policy_rag.retrieve.hybrid import HybridRetriever
from insurance_policy_rag.verify.abstention import abstention_f1, apply_gate, tune_threshold
from insurance_policy_rag.verify.claim_splitter import split_claims
from insurance_policy_rag.verify.nli_verifier import (
    CrossEncoderNLIScorer,
    JudgeFallback,
    LexicalEntailmentScorer,
)
from insurance_policy_rag.verify.premise import PremiseChecker
from insurance_policy_rag.verify.verifier import VerificationOptions

Built = tuple[Path, list[dict[str, Any]], dict[str, Any]]


def _section(r: HybridRetriever, doc_id: str, suffix: str) -> Parent:
    return next(
        p for p in r.parents.values() if p.doc_id == doc_id and p.section_path.endswith(suffix)
    )


def test_claim_splitter() -> None:
    row = "Optional Rider Charges for the Horizon VA: Rider GLWB, Current Annual Charge 1.10%, "
    row += "Maximum Annual Charge 2.00%."
    assert split_claims(row) == [
        "Optional Rider Charges for the Horizon VA: Rider GLWB, Current Annual Charge 1.10%.",
        "Optional Rider Charges for the Horizon VA: Rider GLWB, Maximum Annual Charge 2.00%.",
    ]
    assert split_claims("Under the X, a fee of $5 applies; the limit is 10 days.") == [
        "Under the X, a fee of $5 applies.",
        "Under the X, the limit is 10 days.",
    ]
    assert split_claims("The period is 30 days (45 days for replacements).") == [
        "45 days for replacements.",
        "The period is 30 days.",
    ]
    assert split_claims(CORRECTION_PREFIX + "The fee is $30.") == ["The fee is $30."]
    assert split_claims("Contract Year: Each 12-month period.") == [
        "Contract Year: Each 12-month period."
    ]


def test_lexical_entailment_scorer(retriever: HybridRetriever) -> None:
    scorer = LexicalEntailmentScorer(retriever.lexicon)
    sc = _section(retriever, "aur-va-horizon", "Surrender Charge")
    ok = scorer.score(
        "Surrender Charge Schedule for the Horizon VA: Contract Year 3, Surrender Charge 6%.",
        "aur-va-horizon",
        sc,
    )
    assert ok.supported and ok.score == 1.0
    wrong_number = scorer.score(
        "Surrender Charge Schedule for the Horizon VA: Contract Year 3, Surrender Charge 9%.",
        "aur-va-horizon",
        sc,
    )
    assert not wrong_number.supported
    wrong_entity = scorer.score(
        "Surrender Charge Schedule for the Summit Choice VA: Contract Year 3, Surrender Charge 6%.",
        "aur-va-horizon",
        sc,
    )
    assert not wrong_entity.supported and wrong_entity.reason.startswith("entity mismatch")
    fl = _section(retriever, "aur-va-horizon", "Right to Cancel (Free Look)")
    neg = scorer.score("You may not cancel the Contract within 20 days.", "aur-va-horizon", fl)
    assert not neg.supported and "polarity" in neg.reason


def test_adapters_with_fakes(retriever: HybridRetriever) -> None:
    sc = _section(retriever, "aur-va-horizon", "Surrender Charge")

    class FakeNLI:
        def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
            return np.array([[0.0, 3.0, 0.0]])

    nli = CrossEncoderNLIScorer(model=FakeNLI())
    assert nli.score("anything", "aur-va-horizon", sc).supported

    class Borderline:
        threshold = 0.6

        def score(self, claim: str, cited_doc: str, passage: Parent) -> Any:
            from insurance_policy_rag.verify.nli_verifier import EntailmentResult

            return EntailmentResult(0.5, False, "coverage 0.50")

    class YesJudge:
        calls = 0

        def judge(self, claim: str, evidence: str) -> bool:
            YesJudge.calls += 1
            return True

    wrapped = JudgeFallback(Borderline(), YesJudge())
    res = wrapped.score("c", "aur-va-horizon", sc)
    assert res.supported and YesJudge.calls == 1
    assert not JudgeFallback(Borderline(), None).score("c", "aur-va-horizon", sc).supported


def test_premise_checker(retriever: HybridRetriever) -> None:
    pipe = RagPipeline(retriever)
    checker = PremiseChecker(retriever)
    false = checker.check(
        pipe.analyze(
            "Since the Horizon Variable Annuity has no surrender charge in contract year 3, "
            "can I withdraw everything?"
        )
    )
    assert false is not None and false.status == "contradicted"
    assert false.correction is not None and "6%" in false.correction.text
    assert false.correction.citations[0].doc_id == "aur-va-horizon"
    true = checker.check(
        pipe.analyze(
            "Given that the Horizon Variable Annuity has a seven-year surrender charge period, "
            "what surrender charge applies in contract year 4?"
        )
    )
    assert true is not None and true.status == "supported"
    vague = checker.check(pipe.analyze("Since I like the Horizon VA, what is its M&E charge?"))
    assert vague is not None and vague.status == "unverifiable"
    assert checker.check(pipe.analyze("What is the M&E charge of the Horizon VA?")) is None


def test_verified_pipeline_prunes_misattribution(retriever: HybridRetriever) -> None:
    pipe = RagPipeline(retriever, threshold=0.0)
    q = "What is the current annual charge for the GLWB rider on the SteadyRate 5 Fixed Annuity?"
    rider = [_section(retriever, "aur-va-horizon", "Optional Rider Charges")]
    off = pipe.answer_with_parents(q, rider)
    on = pipe.answer_with_parents(q, rider, verify=True)
    assert not off.abstained
    assert on.abstained and on.abstain_reason == "no_supported_claims"
    assert on.pruned and any(c.reason.startswith("entity mismatch") for c in on.claims)


def test_verified_pipeline_corrects_false_premise(retriever: HybridRetriever) -> None:
    pipe = RagPipeline(retriever, threshold=0.42)
    q = (
        "Since the Horizon Variable Annuity has no surrender charge in contract year 3, can I "
        "withdraw my whole Contract Value that year without paying anything?"
    )
    resp = pipe.answer(q, verify=True)
    assert resp.premise_correction is not None and not resp.abstained
    assert "6%" in resp.answer
    baseline = pipe.answer(q, verify=False)
    assert baseline.premise_correction is None
    no_premise = pipe.answer(q, verify=True, options=VerificationOptions(premise=False))
    assert no_premise.premise_correction is None


def _resp(conf: float, correction: bool = False) -> PipelineResponse:
    cite = Citation(
        doc_id="d", form_number="f", page=1, section_path="s", chunk_id="c", quote_span="q"
    )
    sent = AnswerSentence(text="An answer.", citations=[cite])
    return PipelineResponse(
        question="q",
        answer="An answer.",
        sentences=[sent],
        abstained=False,
        confidence=conf,
        premise_correction=AnswerSentence(text="Fix.", role="premise_correction")
        if correction
        else None,
    )


def test_gate_and_threshold_tuning() -> None:
    assert not apply_gate(_resp(0.6), 0.5).abstained
    gated = apply_gate(_resp(0.3), 0.5)
    assert gated.abstained and gated.abstain_reason == "low_confidence" and gated.pruned
    kept_fix = apply_gate(_resp(0.3, correction=True), 0.5)
    assert not kept_fix.abstained and kept_fix.answer == "Fix." and not kept_fix.sentences
    # Toy dev set: confidences of should-abstain questions are low.
    toy = [
        ("unanswerable", 0.2),
        ("unanswerable", 0.35),
        ("single_fact", 0.4),
        ("single_fact", 0.9),
    ]

    def graded_at(t: float) -> list[dict[str, Any]]:
        return [{"category": c, "abstained": conf < t} for c, conf in toy]

    best = tune_threshold(graded_at, [0.0, 0.3, 0.36, 0.5, 1.0])
    assert best["threshold"] == 0.36 and best["tuned_on"] == "dev"
    assert abstention_f1(graded_at(0.36))[0] == 1.0


def test_stress_perturbations(retriever: HybridRetriever, built: Built) -> None:
    assert perturb_number("The fee is $30 per year.", "$30") == "The fee is $60 per year."
    assert perturb_number("a charge of 1.25% applies", "1.25%") == "a charge of 2.50% applies"
    assert negate("You may cancel the Contract.") == "You may not cancel the Contract."
    _, _, truth = built
    from insurance_policy_rag.config import REPO_ROOT

    qs = [q for q in load_golden(REPO_ROOT / "evals", "test") if q["category"] == "single_fact"]
    out = run_verifier_stress(retriever, qs[:8], truth)
    assert out["n"]["true"] > 0
    assert out["detection_rate"]["numeric"] >= 0.8
