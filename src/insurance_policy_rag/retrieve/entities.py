"""Entity lexicon (products, insurers, jurisdictions, guides/regulations) built from the manifest.

The manifest is the product catalogue a real deployment would also have; nothing here reads the
ground-truth file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Entity:
    entity_id: str
    kind: str  # "product" | "insurer" | "jurisdiction" | "document"
    name: str
    doc_ids: tuple[str, ...]


@dataclass(frozen=True)
class Mention:
    entity: Entity
    surface: str
    start: int
    end: int


class EntityLexicon:
    def __init__(self, manifest: list[dict[str, Any]]) -> None:
        by_id: dict[str, dict[str, Any]] = {}
        surfaces: dict[str, set[str]] = {}

        def add(eid: str, kind: str, name: str, doc_id: str, names: list[str]) -> None:
            e = by_id.setdefault(eid, {"kind": kind, "name": name, "docs": []})
            if doc_id not in e["docs"]:
                e["docs"].append(doc_id)
            for s in names:
                if s:
                    surfaces.setdefault(s.lower(), set()).add(eid)

        for d in manifest:
            doc_id = d["doc_id"]
            if d.get("product"):
                add(
                    f"product:{d['product']}",
                    "product",
                    d["product"],
                    doc_id,
                    [d["product"], *d.get("aliases", [])],
                )
            else:
                add(
                    f"document:{doc_id}",
                    "document",
                    d["title"],
                    doc_id,
                    [d["title"], *d.get("aliases", [])],
                )
            issuer = d["insurer_or_source"]
            add(f"insurer:{issuer}", "insurer", issuer, doc_id, [issuer])
            if d.get("jurisdiction"):
                j = d["jurisdiction"]
                add(f"jurisdiction:{j}", "jurisdiction", j, doc_id, [j, f"State of {j}"])
        # Short insurer names ("Aurelian") when unambiguous.
        firsts: dict[str, list[str]] = {}
        for eid, e in by_id.items():
            if e["kind"] == "insurer":
                firsts.setdefault(e["name"].split()[0].lower(), []).append(eid)
        for first, eids in firsts.items():
            if len(eids) == 1 and first not in surfaces:
                surfaces[first] = {eids[0]}
        self.entities = {
            eid: Entity(eid, e["kind"], e["name"], tuple(e["docs"])) for eid, e in by_id.items()
        }
        # Surfaces that map to more than one entity are ambiguous and ignored.
        self.surfaces = {
            s: self.entities[next(iter(eids))] for s, eids in surfaces.items() if len(eids) == 1
        }
        ordered = sorted(self.surfaces, key=len, reverse=True)
        self._pattern = re.compile(
            r"(?<![\w-])(" + "|".join(re.escape(s) for s in ordered) + r")(?![\w-])",
            re.IGNORECASE,
        )
        self.doc_meta = {d["doc_id"]: d for d in manifest}

    def find(self, text: str) -> list[Mention]:
        return [
            Mention(self.surfaces[m.group(1).lower()], m.group(1), m.start(), m.end())
            for m in self._pattern.finditer(text)
        ]

    def entities_of_doc(self, doc_id: str) -> set[str]:
        return {eid for eid, e in self.entities.items() if doc_id in e.doc_ids}

    def product_of_doc(self, doc_id: str) -> str | None:
        product = self.doc_meta.get(doc_id, {}).get("product")
        return str(product) if product else None

    def strip_mentions(self, text: str) -> str:
        return " ".join(self._pattern.sub(" ", text).split())
