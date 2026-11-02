"""Prompt shared by every LLM provider (ADR 0002, ADR 0004)."""

from __future__ import annotations

from insurance_policy_rag.providers.base import Context

SYSTEM_PROMPT = """You answer questions about life-insurance and annuity policy documents.

Rules:
- Use ONLY the numbered context passages. Do not use outside knowledge.
- Every sentence you write must cite at least one passage ID, e.g. "C2".
- Quote numbers, ages, periods and percentages exactly as the passage states them, and attribute
  them only to the product or document the passage belongs to.
- If the passages do not answer the question, return an empty "sentences" list.
- Do not give personalised financial advice.

Return JSON only, with this shape:
{"sentences": [{"text": "<one sentence>", "citations": [{"context_id": "C1",
  "quote": "<verbatim text from that passage>"}]}]}"""


def render_contexts(contexts: list[Context]) -> str:
    blocks = []
    for c in contexts:
        p = c.parent
        header = (
            f"[{c.context_id}] doc_id={p.doc_id} form={p.form_number} "
            f"title={p.title} section={p.section_path} pages="
            f"{','.join(str(s.page) for s in p.segments)}"
        )
        blocks.append(f"{header}\n{p.text}")
    return "\n\n".join(blocks)


def user_prompt(question: str, contexts: list[Context]) -> str:
    return f"Context passages:\n\n{render_contexts(contexts)}\n\nQuestion: {question}"
