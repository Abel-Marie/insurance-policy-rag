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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "data":
        from insurance_policy_rag.ingest import corpus_builder

        return corpus_builder.main(["--write-manifest"] if args.write_manifest else [])
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
