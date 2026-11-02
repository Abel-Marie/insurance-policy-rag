"""FastAPI service (``api`` extra): ``uvicorn insurance_policy_rag.api.app:app``.

Endpoints
---------
GET  /health                         configuration and the active abstention threshold
POST /ask                            cited answer (verification on by default)
GET  /documents                      manifest (synthetic corpus)
GET  /documents/{doc_id}/pages/{n}   parsed page text, for the citation inspector

Every /ask call is written to the PII-redacted audit log.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from insurance_policy_rag import __version__
from insurance_policy_rag.audit.logger import AuditLogger
from insurance_policy_rag.config import get_settings
from insurance_policy_rag.generate.schema import PipelineResponse
from insurance_policy_rag.ingest.loader import load_parsed_corpus
from insurance_policy_rag.pipeline import RagPipeline
from insurance_policy_rag.providers.factory import make_provider
from insurance_policy_rag.retrieve.hybrid import build_retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    verify: bool = True


class PageText(BaseModel):
    doc_id: str
    page: int
    title: str
    form_number: str
    blocks: list[dict[str, Any]]


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    settings = get_settings()
    retriever = build_retriever(settings)
    return RagPipeline(
        retriever,
        make_provider(settings, retriever),
        settings=settings,
        audit=AuditLogger(settings.audit_log_path),
    )


@lru_cache(maxsize=1)
def get_corpus() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    docs, manifest = load_parsed_corpus(get_settings())
    return {d.doc_id: d for d in docs}, manifest


app = FastAPI(title="insurance-policy-rag", version=__version__)
Pipeline = Annotated[RagPipeline, Depends(get_pipeline)]
Corpus = Annotated[tuple[dict[str, Any], list[dict[str, Any]]], Depends(get_corpus)]


@app.get("/health")
def health(pipe: Pipeline) -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "provider": pipe.provider.name,
        "index_backend": pipe.settings.index_backend,
        "abstention_threshold": pipe.threshold,
        "chunks": len(pipe.retriever.chunks),
    }


@app.post("/ask", response_model=PipelineResponse)
def ask(req: AskRequest, pipe: Pipeline) -> PipelineResponse:
    return pipe.answer(req.question, verify=req.verify)


@app.get("/documents")
def documents(corpus: Corpus) -> list[dict[str, Any]]:
    keys = ("doc_id", "title", "insurer_or_source", "form_number", "document_type", "pages")
    return [{k: d[k] for k in keys} for d in corpus[1]]


@app.get("/documents/{doc_id}/pages/{page}", response_model=PageText)
def page_text(doc_id: str, page: int, corpus: Corpus) -> PageText:
    docs = corpus[0]
    if doc_id not in docs:
        raise HTTPException(status_code=404, detail=f"unknown document {doc_id}")
    doc = docs[doc_id]
    if not 1 <= page <= doc.page_count:
        raise HTTPException(status_code=404, detail=f"{doc_id} has {doc.page_count} pages")
    blocks = [
        {"kind": b.kind, "section_path": b.section_path, "text": b.text, "caption": b.caption}
        for b in doc.blocks
        if b.page == page
    ]
    return PageText(
        doc_id=doc_id, page=page, title=doc.title, form_number=doc.form_number, blocks=blocks
    )
