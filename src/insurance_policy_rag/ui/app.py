"""Streamlit citation inspector (``ui`` extra).

Run: ``streamlit run src/insurance_policy_rag/ui/app.py``.

Ask a question, read the verified answer, and click any citation to see the exact PDF page (with
the quoted row or sentence highlighted) or Markdown page it came from. Runs in-process against the
same pipeline as the API; no network calls with the default configuration.
"""

from __future__ import annotations

import streamlit as st

from insurance_policy_rag.config import get_settings
from insurance_policy_rag.ingest.loader import load_parsed_corpus
from insurance_policy_rag.models import ParsedDocument
from insurance_policy_rag.pipeline import RagPipeline, build_pipeline
from insurance_policy_rag.ui.render import citation_label, highlight_html, pdf_page_png

st.set_page_config(page_title="Policy RAG citation inspector", layout="wide")


@st.cache_resource
def pipeline() -> RagPipeline:
    return build_pipeline()


@st.cache_resource
def parsed_docs() -> dict[str, ParsedDocument]:
    docs, _ = load_parsed_corpus(get_settings())
    return {d.doc_id: d for d in docs}


st.title("Policy document assistant")
st.caption(
    "Synthetic corpus: every insurer and product is invented. Answers cite document, form, "
    "page and section; unsupported claims are removed and the assistant abstains when it cannot "
    "verify an answer."
)
question = st.text_input(
    "Question",
    value="What surrender charge applies in contract year 3 of the Horizon Variable Annuity?",
)
verify = st.toggle("Verify claims and abstain when unsupported", value=True)

if question:
    resp = pipeline().answer(question, verify=verify)
    left, right = st.columns([3, 2])
    with left:
        if resp.premise_correction is not None:
            st.warning(resp.premise_correction.text)
        if resp.abstained:
            st.info(resp.answer)
        citations = []
        for i, s in enumerate(resp.sentences):
            st.markdown(f"**{i + 1}.** {s.text}")
            for c in s.citations:
                citations.append(c)
                st.caption(f"[{len(citations)}] {citation_label(c)}")
        if resp.pruned:
            with st.expander(f"Removed by the verifier ({len(resp.pruned)})"):
                for s in resp.pruned:
                    st.markdown(f"~~{s.text}~~")
        st.caption(
            f"confidence {resp.confidence} · provider {resp.provider} · {resp.latency_ms:.0f} ms"
        )
    with right:
        all_cites = citations + (
            resp.premise_correction.citations if resp.premise_correction else []
        )
        if all_cites:
            idx = st.selectbox(
                "Inspect citation",
                range(len(all_cites)),
                format_func=lambda i: f"[{i + 1}] {citation_label(all_cites[i])}",
            )
            c = all_cites[idx]
            path_pdf = get_settings().corpus_dir / f"{c.doc_id}.pdf"
            if path_pdf.exists():
                st.image(pdf_page_png(path_pdf, c.page, c.quote_span), use_container_width=True)
            else:
                doc = parsed_docs()[c.doc_id]
                text = "\n\n".join(b.text for b in doc.blocks if b.page == c.page)
                st.markdown(highlight_html(text, c.quote_span), unsafe_allow_html=True)
            st.code(c.quote_span)
