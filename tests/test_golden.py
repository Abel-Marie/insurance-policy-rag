from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from insurance_policy_rag.config import REPO_ROOT
from insurance_policy_rag.evals.golden import CATEGORY_COUNTS, build_golden, load_golden
from insurance_policy_rag.evals.graders import contains_fact

Built = tuple[Path, list[dict[str, Any]], dict[str, Any]]
EVALS = REPO_ROOT / "evals"


def test_committed_golden_set_is_reproducible(built: Built) -> None:
    _, _, truth = built
    fresh = {q["id"]: q for q in build_golden(truth, seed=20261102)}
    committed = load_golden(EVALS)
    assert len(committed) == 200
    assert all(fresh[q["id"]] == q for q in committed)


def test_counts_and_stratified_split() -> None:
    qs = load_golden(EVALS)
    assert Counter(q["category"] for q in qs) == CATEGORY_COUNTS
    assert Counter(q["split"] for q in qs) == {"dev": 100, "test": 100}
    for cat in CATEGORY_COUNTS:
        per = Counter(q["split"] for q in qs if q["category"] == cat)
        assert abs(per["dev"] - per["test"]) <= 1, cat
    assert len({q["question"] for q in qs}) == 200


def test_gold_annotations_are_grounded(built: Built) -> None:
    _, _, truth = built
    for q in load_golden(EVALS):
        if q["expected"] in ("answer", "correct_premise"):
            assert q["gold"] and q["key_facts"]
            for g in q["gold"]:
                fact = truth[g["doc_id"]]["facts"][g["fact"]]
                assert g["anchors"] and all(a["page"] >= 1 for a in g["anchors"])
                assert {a["section_path"] for a in g["anchors"]} == {
                    a["section_path"] for a in fact["anchors"]
                }
            evidence = " ".join(
                a["evidence"]
                for g in q["gold"]
                for a in truth[g["doc_id"]]["facts"][g["fact"]]["anchors"]
            )
            for kf in q["key_facts"]:
                assert contains_fact(evidence, kf), (q["id"], kf)
        else:
            assert not q.get("gold")


def test_absent_feature_traps_really_lack_the_feature(built: Built) -> None:
    _, _, truth = built
    traps = [q for q in load_golden(EVALS) if q.get("trap") == "absent_feature"]
    assert len(traps) == 16
    for q in traps:
        doc = truth[q["trap_doc"]]
        name = doc["product"]
        assert name in q["question"] or any(a in q["question"] for a in doc["aliases"])
    # Every false premise names a value different from the documented one.
    for q in load_golden(EVALS):
        if q["category"] == "false_premise":
            assert q["premise"]["true_value"] not in q["question"]
