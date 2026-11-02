from __future__ import annotations

from pathlib import Path
from typing import Any

from insurance_policy_rag.evals.graders import GroundTruthJudge, contains_fact, summarize
from insurance_policy_rag.retrieve.hybrid import HybridRetriever

Built = tuple[Path, list[dict[str, Any]], dict[str, Any]]


def test_contains_fact_normalisation() -> None:
    assert contains_fact("following the Annuitant's 100th birthday", "100")
    assert contains_fact("a fee of $1,000 per year", "$1000")
    assert contains_fact("within two (2) years from issue", "2 years")
    assert contains_fact("a 31-day grace period", "31 days")
    assert not contains_fact("a fee of $35", "$3")
    assert not contains_fact("rate of 16%", "6%")


def test_ground_truth_judge(built: Built, retriever: HybridRetriever) -> None:
    _, _, truth = built
    judge = GroundTruthJudge(truth, retriever.lexicon)
    year3 = truth["aur-va-horizon"]["facts"]["surrender_y3"]["value"]
    ok, _ = judge.support(
        f"Surrender Charge Schedule for the Horizon VA: Contract Year 3, Surrender Charge {year3}.",
        ["aur-va-horizon"],
    )
    assert ok
    ok, why = judge.support(
        f"Surrender Charge Schedule for the Horizon VA: Contract Year 3, Surrender Charge "
        f"{int(year3.rstrip('%')) + 3}%.",
        ["aur-va-horizon"],
    )
    assert not ok and why == "no supporting unit"
    ok, why = judge.support(
        f"Surrender Charge Schedule for the SteadyRate 5: Contract Year 3, Surrender Charge "
        f"{year3}.",
        ["aur-va-horizon"],
    )
    assert not ok and why.startswith("entity mismatch")
    assert judge.support("Anything at all.", []) == (False, "no citation")


def _r(cat: str, abstained: bool, **kw: Any) -> dict[str, Any]:
    return {
        "category": cat,
        "abstained": abstained,
        "sentences": kw.pop("sentences", []),
        "claims": [],
        "latency_ms": 1.0,
        **kw,
    }


def test_summary_abstention_metrics() -> None:
    results = [
        _r("unanswerable", True),
        _r("unanswerable", False, sentences=[{"supported_gt": True}]),
        _r("out_of_scope", True),
        _r("single_fact", True, correct=False),
        _r("single_fact", False, correct=True, sentences=[{"supported_gt": True}]),
        _r("false_premise", False, premise_corrected=True, sentences=[{"supported_gt": False}]),
    ]
    s = summarize(results)
    assert s["abstention_precision"] == round(2 / 3, 4)
    assert s["abstention_recall"] == round(2 / 3, 4)
    assert s["answer_accuracy"] == 0.5
    assert s["unsupported_sentence_rate"] == round(1 / 3, 4)
    assert s["false_premise_correction_rate"] == 1.0
    # answered: unanswerable (error), single_fact (ok), false_premise (unsupported -> error)
    assert s["answered_error_rate"] == round(2 / 3, 4)
