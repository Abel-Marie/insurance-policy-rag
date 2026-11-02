"""Map an LLM's JSON answer (context IDs + quotes) to structured citations (ADR 0002).

Unknown context IDs are dropped; a quote that cannot be found in the cited passage is replaced by
the passage's best-matching evidence unit (lexical overlap), so every citation still points at a
real page and span. Sentences left without any valid citation are dropped.
"""

from __future__ import annotations

import json
import re
from typing import Any

from insurance_policy_rag.generate.evidence import units_from_parent
from insurance_policy_rag.generate.schema import AnswerSentence, Citation, DraftAnswer
from insurance_policy_rag.providers.base import Context
from insurance_policy_rag.text import content_terms

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(raw: str) -> dict[str, Any]:
    m = _JSON_BLOCK.search(raw or "")
    if not m:
        return {"sentences": []}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"sentences": []}
    return data if isinstance(data, dict) else {"sentences": []}


def _citation(ctx: Context, quote: str) -> Citation | None:
    units = units_from_parent(ctx.parent, ctx.rank)
    if not units:
        return None
    norm = " ".join(quote.split())
    exact = [u for u in units if norm and (norm in u.text or u.text in norm)]
    if exact:
        return exact[0].citation()
    q = set(content_terms(quote))
    best = max(units, key=lambda u: len(q & set(content_terms(u.rendered))))
    return best.citation()


def map_citations(raw: str, contexts: list[Context], provider: str, model: str) -> DraftAnswer:
    by_id = {c.context_id: c for c in contexts}
    sentences: list[AnswerSentence] = []
    for s in parse_json(raw).get("sentences", []):
        if not isinstance(s, dict) or not str(s.get("text", "")).strip():
            continue
        cites = []
        for c in s.get("citations", []) or []:
            ctx = by_id.get(str(c.get("context_id", "")))
            if ctx is None:
                continue
            cit = _citation(ctx, str(c.get("quote", "")))
            if cit is not None:
                cites.append(cit)
        if cites:
            sentences.append(AnswerSentence(text=str(s["text"]).strip(), citations=cites))
    return DraftAnswer(
        sentences=sentences, abstained=not sentences, provider=provider, model=model, raw=raw
    )
