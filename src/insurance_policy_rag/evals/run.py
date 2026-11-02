"""Evaluation runner.

``python -m insurance_policy_rag.evals.run --config baseline --split test`` runs one configuration;
``--all`` runs every configuration used in docs/findings.md and writes ``evals/results/``.

Configurations
--------------
baseline   hybrid retrieval + rerank, local_grounded generator, no verification
oracle     generator receives the gold parent sections (upper bound for retrieval errors)
null       generator receives no context (must abstain on everything)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from insurance_policy_rag.config import Settings, get_settings
from insurance_policy_rag.evals.golden import load_golden
from insurance_policy_rag.evals.graders import GroundTruthJudge, grade, summarize
from insurance_policy_rag.models import Parent
from insurance_policy_rag.pipeline import RagPipeline
from insurance_policy_rag.retrieve.hybrid import HybridRetriever, build_retriever


class EvalContext:
    """Holds the retriever(s), pipeline, ground truth and golden set for a run."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._retrievers: dict[str, HybridRetriever] = {}
        self.truth: dict[str, Any] = json.loads(
            (self.settings.corpus_dir / "ground_truth.json").read_text(encoding="utf-8")
        )
        self.golden = load_golden(self.settings.evals_dir)
        self.judge = GroundTruthJudge(self.truth, self.retriever("section").lexicon)

    def retriever(self, strategy: str = "section") -> HybridRetriever:
        if strategy not in self._retrievers:
            self._retrievers[strategy] = build_retriever(self.settings, strategy)
        return self._retrievers[strategy]

    def pipeline(self, strategy: str = "section") -> RagPipeline:
        return RagPipeline(self.retriever(strategy), settings=self.settings)

    def questions(self, split: str) -> list[dict[str, Any]]:
        return [q for q in self.golden if split == "all" or q["split"] == split]

    def gold_parents(self, q: dict[str, Any]) -> list[Parent]:
        r = self.retriever("section")
        wanted = {(g["doc_id"], a["section_path"]) for g in q.get("gold", []) for a in g["anchors"]}
        return [p for p in r.parents.values() if (p.doc_id, p.section_path) in wanted]


def run_config(ctx: EvalContext, config: str, split: str) -> dict[str, Any]:
    pipe = ctx.pipeline("section")
    results = []
    for q in ctx.questions(split):
        if config == "baseline":
            resp = pipe.answer(q["question"])
        elif config == "oracle":
            resp = pipe.answer_with_parents(q["question"], ctx.gold_parents(q))
        elif config == "null":
            resp = pipe.answer_with_parents(q["question"], [])
        else:
            raise ValueError(f"unknown config {config!r}")
        results.append(grade(q, resp, ctx.judge))
    return {"config": config, "split": split, "summary": summarize(results), "results": results}


def write_result(out_dir: Path, name: str, payload: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run_all(ctx: EvalContext, out_dir: Path) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for config in ("baseline", "oracle", "null"):
        for split in ("dev", "test"):
            payload = run_config(ctx, config, split)
            write_result(out_dir, f"{config}_{split}", payload)
            summaries[f"{config}_{split}"] = payload["summary"]
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--split", default="test", choices=["dev", "test", "all"])
    parser.add_argument("--all", action="store_true", help="run every configuration")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    ctx = EvalContext()
    out_dir = args.out or ctx.settings.evals_dir / "results"
    if args.all:
        from insurance_policy_rag.evals.report import write_report

        summaries = run_all(ctx, out_dir)
        write_report(out_dir, summaries)
        print(f"wrote {len(summaries)} result files and summary.md to {out_dir}")
        return 0
    payload = run_config(ctx, args.config, args.split)
    print(json.dumps(payload["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
