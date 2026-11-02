"""Evaluation runner.

``python -m insurance_policy_rag.evals.run --config verified --split test`` runs one configuration;
``--all`` runs everything reported in docs/findings.md and writes ``evals/results/``;
``--gate`` checks the committed results against ``evals/thresholds.yaml``.

Configurations
--------------
baseline               hybrid retrieval + rerank, local_grounded generator, no verification
verify_claims          + claim-level entailment verification and pruning
verify_claims_premise  + false-premise detection and correction
verified               + abstention gate at the dev-tuned threshold (the shipped configuration)
oracle                 generator receives the gold sections (verification off)
null                   generator receives no context (must abstain on everything)
naive                  baseline with naive fixed-size chunks

The abstention threshold is tuned on **dev only** (maximising abstention F1, ties to the lowest
threshold) and written to ``evals/results/abstention_threshold.json`` before any test run uses it.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from insurance_policy_rag.config import Settings, get_settings
from insurance_policy_rag.evals.gate import check, load_thresholds
from insurance_policy_rag.evals.golden import load_golden
from insurance_policy_rag.evals.graders import ANSWERABLE, GroundTruthJudge, grade, summarize
from insurance_policy_rag.evals.retrieval_eval import RETRIEVAL_CONFIGS, evaluate_retrieval
from insurance_policy_rag.evals.verifier_stress import run_verifier_stress
from insurance_policy_rag.generate.schema import PipelineResponse
from insurance_policy_rag.ingest.loader import ensure_corpus
from insurance_policy_rag.models import Parent
from insurance_policy_rag.pipeline import RagPipeline, resolve_threshold
from insurance_policy_rag.retrieve.hybrid import HybridRetriever, build_retriever
from insurance_policy_rag.verify.abstention import THRESHOLD_FILE, apply_gate, tune_threshold
from insurance_policy_rag.verify.verifier import VerificationOptions

CONFIGS: dict[str, tuple[bool, VerificationOptions | None]] = {
    "baseline": (False, None),
    "naive": (False, None),
    "verify_claims": (True, VerificationOptions(claims=True, premise=False, gate=False)),
    "verify_claims_premise": (True, VerificationOptions(claims=True, premise=True, gate=False)),
    "verified": (True, VerificationOptions(claims=True, premise=True, gate=True)),
}
THRESHOLD_GRID = [round(i * 0.02, 2) for i in range(51)]
Pairs = list[tuple[dict[str, Any], PipelineResponse]]


class EvalContext:
    """Holds the retriever(s), ground truth, golden set and the threshold for a run."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        ensure_corpus(self.settings)
        self._retrievers: dict[str, HybridRetriever] = {}
        self.truth: dict[str, Any] = json.loads(
            (self.settings.corpus_dir / "ground_truth.json").read_text(encoding="utf-8")
        )
        self.golden = load_golden(self.settings.evals_dir)
        self.judge = GroundTruthJudge(self.truth, self.retriever("section").lexicon)
        self.threshold = resolve_threshold(self.settings)
        self._cache: dict[tuple[str, str], Pairs] = {}

    def retriever(self, strategy: str = "section") -> HybridRetriever:
        if strategy not in self._retrievers:
            self._retrievers[strategy] = build_retriever(self.settings, strategy)
        return self._retrievers[strategy]

    def pipeline(self, strategy: str = "section") -> RagPipeline:
        return RagPipeline(
            self.retriever(strategy), settings=self.settings, threshold=self.threshold
        )

    def questions(self, split: str) -> list[dict[str, Any]]:
        return [q for q in self.golden if split == "all" or q["split"] == split]

    def gold_parents(self, q: dict[str, Any]) -> list[Parent]:
        r = self.retriever("section")
        wanted = {(g["doc_id"], a["section_path"]) for g in q.get("gold", []) for a in g["anchors"]}
        return [p for p in r.parents.values() if (p.doc_id, p.section_path) in wanted]

    def responses(self, config: str, split: str) -> Pairs:
        key = (config, split)
        if key in self._cache and config != "verified":
            return self._cache[key]
        pipe = self.pipeline("naive" if config == "naive" else "section")
        pairs: Pairs = []
        for q in self.questions(split):
            if config == "oracle":
                resp = pipe.answer_with_parents(q["question"], self.gold_parents(q))
            elif config == "null":
                resp = pipe.answer_with_parents(q["question"], [])
            else:
                verify, options = CONFIGS[config]
                resp = pipe.answer(q["question"], verify=verify, options=options)
            pairs.append((q, resp))
        self._cache[key] = pairs
        return pairs


def grade_pairs(ctx: EvalContext, pairs: Pairs, gate: float | None = None) -> list[dict[str, Any]]:
    return [grade(q, apply_gate(r, gate) if gate is not None else r, ctx.judge) for q, r in pairs]


def run_config(ctx: EvalContext, config: str, split: str) -> dict[str, Any]:
    results = grade_pairs(ctx, ctx.responses(config, split))
    payload: dict[str, Any] = {
        "config": config,
        "split": split,
        "summary": summarize(results),
        "results": results,
    }
    if config == "verified":
        payload["threshold"] = ctx.threshold
    return payload


def write_result(out_dir: Path, name: str, payload: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def run_retrieval_ablation(ctx: EvalContext, split: str) -> dict[str, Any]:
    qs = ctx.questions(split)
    return {
        name: evaluate_retrieval(ctx.retriever("section"), qs, ctx.truth, **cfg)
        for name, cfg in RETRIEVAL_CONFIGS.items()
    }


def run_chunking_ablation(ctx: EvalContext, split: str) -> dict[str, Any]:
    qs = ctx.questions(split)
    out: dict[str, Any] = {}
    for strategy in ("naive", "section"):
        retr = ctx.retriever(strategy)
        e2e = run_config(ctx, "naive" if strategy == "naive" else "baseline", split)
        out[strategy] = {
            "n_chunks": len(retr.chunks),
            "table_questions": evaluate_retrieval(
                retr, qs, ctx.truth, categories=("numeric_table",)
            ),
            "all_answerable": evaluate_retrieval(retr, qs, ctx.truth, categories=ANSWERABLE),
            "answer_accuracy_table_questions": e2e["summary"]["by_category"]["numeric_table"][
                "accuracy"
            ],
            "answer_accuracy_all_answerable": e2e["summary"]["answer_accuracy"],
        }
    return out


def tune(ctx: EvalContext) -> dict[str, Any]:
    """Tune the abstention threshold on dev, using pre-gate verified responses."""
    pairs = ctx.responses("verify_claims_premise", "dev")
    graded_at: Callable[[float], list[dict[str, Any]]] = lambda t: grade_pairs(ctx, pairs, t)  # noqa: E731
    result = tune_threshold(graded_at, THRESHOLD_GRID)
    ctx.threshold = float(result["threshold"])
    return result


CURVE_KEYS = (
    "coverage",
    "answered_error_rate",
    "unsupported_claim_rate",
    "answer_accuracy",
    "abstention_precision",
    "abstention_recall",
)


def coverage_curve(ctx: EvalContext, split: str) -> dict[str, Any]:
    """Sweep the gate threshold over unverified and verified (claims + premise) answers."""
    out: dict[str, Any] = {}
    for name, config in (("unverified", "baseline"), ("verified", "verify_claims_premise")):
        pairs = ctx.responses(config, split)
        points = []
        for t in THRESHOLD_GRID:
            s = summarize(grade_pairs(ctx, pairs, t))
            points.append({"threshold": t, **{k: s[k] for k in CURVE_KEYS}})
        out[name] = points
    return out


def latency_benchmark(ctx: EvalContext, split: str = "test", repeats: int = 3) -> dict[str, Any]:
    """Warm up, then time verification OFF and ON interleaved per question (median of repeats)."""
    pipe = ctx.pipeline("section")
    qs = [q["question"] for q in ctx.questions(split)]
    for q in qs[:10]:
        pipe.answer(q, verify=False)
        pipe.answer(q, verify=True)
    per_q: dict[str, list[float]] = {"off": [], "on": []}
    for q in qs:
        runs: dict[str, list[float]] = {"off": [], "on": []}
        for _ in range(repeats):
            for mode, verify in (("off", False), ("on", True)):
                t0 = time.perf_counter()
                pipe.answer(q, verify=verify)
                runs[mode].append((time.perf_counter() - t0) * 1000)
        for mode in per_q:
            per_q[mode].append(statistics.median(runs[mode]))
    out: dict[str, Any] = {"split": split, "repeats": repeats, "machine": platform.platform()}
    for mode, xs in per_q.items():
        xs = sorted(xs)
        out[mode] = {
            "n": len(xs),
            "p50_ms": round(xs[len(xs) // 2], 2),
            "p95_ms": round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 2),
        }
    return out


def run_all(ctx: EvalContext, out_dir: Path) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for config in ("baseline", "oracle", "null"):
        for split in ("dev", "test"):
            payload = run_config(ctx, config, split)
            write_result(out_dir, f"{config}_{split}", payload)
            summaries[f"{config}_{split}"] = payload["summary"]
    for split in ("dev", "test"):
        summaries[f"retrieval_ablation_{split}"] = run_retrieval_ablation(ctx, split)
        summaries[f"chunking_ablation_{split}"] = run_chunking_ablation(ctx, split)
    # Phase 2: tune on dev, then evaluate verification configurations on both splits.
    tuning = tune(ctx)
    write_result(out_dir, THRESHOLD_FILE.removesuffix(".json"), tuning)
    summaries["abstention_threshold"] = {
        k: tuning[k] for k in ("threshold", "objective", "tuned_on", "dev_at_threshold")
    }
    for config in ("verify_claims", "verify_claims_premise", "verified"):
        for split in ("dev", "test"):
            payload = run_config(ctx, config, split)
            write_result(out_dir, f"{config}_{split}", payload)
            summaries[f"{config}_{split}"] = payload["summary"]
    for split in ("dev", "test"):
        curve = coverage_curve(ctx, split)
        write_result(out_dir, f"coverage_curve_{split}", curve)
        summaries[f"coverage_curve_{split}"] = curve
    summaries["latency_benchmark"] = latency_benchmark(ctx, "test")
    summaries["verifier_stress_test"] = run_verifier_stress(
        ctx.retriever("section"), ctx.questions("test"), ctx.truth
    )
    return summaries


def run_gate(ctx: EvalContext) -> tuple[list[str], dict[str, Any]]:
    thresholds = load_thresholds(ctx.settings.evals_dir / "thresholds.yaml")
    payload = run_config(ctx, thresholds.get("config", "verified"), thresholds.get("split", "test"))
    return check(payload["summary"], thresholds), payload["summary"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="verified", choices=[*CONFIGS, "oracle", "null"])
    parser.add_argument("--split", default="test", choices=["dev", "test", "all"])
    parser.add_argument("--all", action="store_true", help="run every configuration")
    parser.add_argument("--gate", action="store_true", help="enforce evals/thresholds.yaml")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    ctx = EvalContext()
    out_dir = args.out or ctx.settings.evals_dir / "results"
    if args.gate:
        problems, summary = run_gate(ctx)
        for p in problems:
            print(f"GATE FAIL: {p}", file=sys.stderr)
        if not problems:
            keys = ("answer_accuracy", "unsupported_claim_rate", "abstention_recall")
            print("gate passed: " + ", ".join(f"{k}={summary[k]}" for k in keys))
        return 1 if problems else 0
    if args.all:
        from insurance_policy_rag.evals.report import write_report

        summaries = run_all(ctx, out_dir)
        write_report(out_dir, summaries)
        print(f"threshold (tuned on dev) = {ctx.threshold}; results in {out_dir}")
        return 0
    payload = run_config(ctx, args.config, args.split)
    print(json.dumps(payload["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
