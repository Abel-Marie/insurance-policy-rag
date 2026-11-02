"""Command-line entry point: ``python -m insurance_policy_rag.cli <command>``."""

from __future__ import annotations

import argparse
import sys

from insurance_policy_rag import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ipr", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")
    data = sub.add_parser("data", help="build the synthetic corpus and verify the manifest")
    data.add_argument("--write-manifest", action="store_true")
    index = sub.add_parser("index", help="parse, chunk and index the corpus; print statistics")
    index.add_argument("--chunker", choices=["section", "naive"], default=None)
    ask = sub.add_parser("ask", help="answer one question with citations")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full response as JSON")
    ask.add_argument("--no-verify", action="store_true", help="skip claim verification/gating")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "data":
        from insurance_policy_rag.ingest import corpus_builder

        return corpus_builder.main(["--write-manifest"] if args.write_manifest else [])
    if args.command == "index":
        from insurance_policy_rag.retrieve.hybrid import build_retriever

        r = build_retriever(strategy=args.chunker)
        kinds: dict[str, int] = {}
        for c in r.chunks:
            kinds[c.kind] = kinds.get(c.kind, 0) + 1
        print(
            f"{len(r.chunks)} child chunks {kinds}, {len(r.parents)} parents, "
            f"{len(r.lexicon.entities)} entities, embedding dim {r.embedder.dim}"
        )
        return 0
    if args.command == "ask":
        from insurance_policy_rag.pipeline import build_pipeline

        resp = build_pipeline().answer(args.question, verify=not args.no_verify)
        print(resp.model_dump_json(indent=1) if args.json else resp.render())
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
