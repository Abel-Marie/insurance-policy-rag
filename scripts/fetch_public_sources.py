"""Fetch public policy documents (SEC EDGAR filings, NAIC-style guides) listed in a YAML file.

NOT part of the default pipeline and never run in CI: the repository evaluates only on the
synthetic corpus produced by ``make data``. This script exists so the same parser / chunker / index
can be pointed at real public documents.

Usage::

    uv run python scripts/fetch_public_sources.py corpus/public_sources.example.yaml \
        --out data/raw/public --user-agent "Your Name your.email@example.com" --yes

Source file format (one entry per document)::

    documents:
      - doc_id: example-n4-prospectus
        url: https://www.sec.gov/Archives/edgar/data/<CIK>/<ACCESSION>/<FILE>.pdf
        document_type: sec_form_n4_prospectus
        form_number: "<form number as printed>"

SEC asks automated clients to send a descriptive User-Agent with contact details and to stay
under 10 requests per second; this script sends one request per second.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

import yaml


def fetch(url: str, user_agent: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # URLs are user-provided
        data: bytes = resp.read()
        return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("sources", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/raw/public"))
    parser.add_argument("--user-agent", required=True)
    parser.add_argument("--yes", action="store_true", help="actually download (network access)")
    args = parser.parse_args(argv)

    spec = yaml.safe_load(args.sources.read_text(encoding="utf-8"))
    docs = spec.get("documents", [])
    if not args.yes:
        for d in docs:
            print(f"would fetch {d['doc_id']}: {d['url']}")
        print("dry run; pass --yes to download")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for d in docs:
        suffix = Path(d["url"]).suffix or ".bin"
        target = args.out / f"{d['doc_id']}{suffix}"
        data = fetch(d["url"], args.user_agent)
        target.write_bytes(data)
        manifest.append({**d, "path": str(target), "sha256": hashlib.sha256(data).hexdigest()})
        print(f"fetched {d['doc_id']} ({len(data):,} bytes)")
        time.sleep(1.0)
    (args.out / "manifest.yaml").write_text(
        yaml.safe_dump({"documents": manifest}, sort_keys=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
