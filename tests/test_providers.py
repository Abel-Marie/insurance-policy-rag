from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from insurance_policy_rag.config import Settings
from insurance_policy_rag.generate.citation_mapper import map_citations, parse_json
from insurance_policy_rag.index.azure_search_store import AzureSearchStore, doc_key
from insurance_policy_rag.index.factory import make_store
from insurance_policy_rag.index.local_store import LocalVectorStore
from insurance_policy_rag.index.pgvector_store import PgVectorStore, to_literal
from insurance_policy_rag.index.qdrant_store import QdrantStore, point_id
from insurance_policy_rag.pipeline import RagPipeline
from insurance_policy_rag.providers.anthropic_direct import AnthropicDirectProvider
from insurance_policy_rag.providers.azure_openai import AzureOpenAIProvider
from insurance_policy_rag.providers.base import make_contexts
from insurance_policy_rag.providers.bedrock_claude import BedrockClaudeProvider
from insurance_policy_rag.providers.factory import make_provider
from insurance_policy_rag.providers.local_grounded import LocalGroundedProvider
from insurance_policy_rag.retrieve.hybrid import HybridRetriever

Q = "What surrender charge applies in contract year 3 of the Horizon Variable Annuity?"


def _answer(text: str, quote: str = "| 3 | 6% |", cid: str = "C1") -> str:
    return json.dumps(
        {"sentences": [{"text": text, "citations": [{"context_id": cid, "quote": quote}]}]}
    )


class FakeMessages:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.text, self.stop_reason = text, stop_reason
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="text", text=self.text)],
        )


def _anthropic_client(text: str, stop_reason: str = "end_turn") -> Any:
    msgs = FakeMessages(text, stop_reason)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs), messages=msgs)


def _top_parent_contexts(retriever: HybridRetriever) -> Any:
    res = retriever.retrieve(Q)
    return make_contexts(res.parents)


def test_anthropic_direct_request_and_verified_answer(retriever: HybridRetriever) -> None:
    client = _anthropic_client(
        _answer("The Horizon Variable Annuity surrender charge in contract year 3 is 6%.")
    )
    provider = AnthropicDirectProvider(client=client)
    pipe = RagPipeline(retriever, provider=provider, threshold=0.42)
    resp = pipe.answer(Q, verify=True)
    call = client.beta.messages.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in call and "thinking" not in call
    assert "[C1] doc_id=aur-va-horizon" in call["messages"][0]["content"]
    assert not resp.abstained and resp.provider == "anthropic_direct"
    assert resp.sentences[0].citations[0].quote_span == "| 3 | 6% |"
    assert all(c.supported for c in resp.claims)


def test_verifier_prunes_llm_number_hallucination(retriever: HybridRetriever) -> None:
    client = _anthropic_client(
        _answer("The Horizon Variable Annuity surrender charge in contract year 3 is 9%.")
    )
    pipe = RagPipeline(retriever, provider=AnthropicDirectProvider(client=client), threshold=0.42)
    off = pipe.answer(Q, verify=False)
    on = pipe.answer(Q, verify=True)
    assert "9%" in off.answer
    assert on.abstained and on.pruned
    assert not on.claims[0].supported


def test_refusal_becomes_abstention(retriever: HybridRetriever) -> None:
    provider = AnthropicDirectProvider(client=_anthropic_client("", stop_reason="refusal"))
    resp = RagPipeline(retriever, provider=provider).answer(Q, verify=False)
    assert resp.abstained


def test_bedrock_and_azure_adapters(retriever: HybridRetriever) -> None:
    ctx = _top_parent_contexts(retriever)
    text = _answer("The year 3 surrender charge is 6%.")
    bedrock_client = _anthropic_client(text)
    draft = BedrockClaudeProvider(client=bedrock_client).generate(Q, None, ctx)  # type: ignore[arg-type]
    assert bedrock_client.messages.calls[0]["model"] == "anthropic.claude-sonnet-5-5"
    assert draft.sentences and draft.provider == "bedrock_claude"

    calls: list[dict[str, Any]] = []

    def create(**kw: Any) -> Any:
        calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    azure = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    draft = AzureOpenAIProvider(deployment="gpt-deploy", client=azure).generate(Q, None, ctx)  # type: ignore[arg-type]
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[0]["model"] == "gpt-deploy"
    assert draft.sentences[0].citations[0].doc_id == ctx[0].parent.doc_id


def test_citation_mapper_rejects_unknown_ids_and_bad_json(retriever: HybridRetriever) -> None:
    ctx = _top_parent_contexts(retriever)
    assert map_citations(_answer("x", cid="C99"), ctx, "p", "m").abstained
    assert map_citations("not json", ctx, "p", "m").abstained
    assert parse_json('prefix {"sentences": []} suffix') == {"sentences": []}
    # A quote that is not verbatim is snapped to the closest evidence unit of that passage.
    d = map_citations(_answer("Year 3: 6%.", quote="surrender charge 6 percent"), ctx, "p", "m")
    assert d.sentences[0].citations[0].doc_id == ctx[0].parent.doc_id


def test_factories_default_to_offline(retriever: HybridRetriever) -> None:
    assert isinstance(make_provider(Settings(), retriever), LocalGroundedProvider)
    assert isinstance(make_store(Settings()), LocalVectorStore)
    with pytest.raises(ValueError):
        make_provider(Settings.model_construct(provider="nope"), retriever)  # type: ignore[arg-type]


def test_qdrant_adapter_with_fake_client() -> None:
    stored: dict[str, Any] = {}

    class Client:
        def upsert(self, collection_name: str, points: list[Any]) -> None:
            for p in points:
                stored[p["id"]] = p

        def query_points(self, **kw: Any) -> Any:
            assert kw["query_filter"]["must"][0]["match"]["any"] == ["d1"]
            pts = [SimpleNamespace(payload=p["payload"], score=0.9) for p in stored.values()]
            return SimpleNamespace(points=pts[: kw["limit"]])

    models = SimpleNamespace(
        PointStruct=lambda **kw: kw,
        Filter=lambda must: {"must": must},
        FieldCondition=lambda key, match: {"key": key, "match": match},
        MatchAny=lambda any: {"any": any},
    )
    store = QdrantStore(client=Client(), models=models)
    store.upsert(["d1::c0001"], np.ones((1, 3)), [{"doc_id": "d1"}])
    assert point_id("d1::c0001") in stored
    hits = store.search(np.ones(3), 5, doc_ids=["d1"])
    assert hits[0].id == "d1::c0001" and hits[0].payload["doc_id"] == "d1"


def test_azure_search_adapter_with_fake_client() -> None:
    uploaded: list[dict[str, Any]] = []

    class Client:
        def merge_or_upload_documents(self, documents: list[dict[str, Any]]) -> None:
            uploaded.extend(documents)

        def search(self, **kw: Any) -> list[dict[str, Any]]:
            assert kw["filter"] == "doc_id eq 'd1'" and kw["top"] == 2
            return [{"chunk_id": "d1::c0001", "doc_id": "d1", "@search.score": 0.8}]

    store = AzureSearchStore(client=Client())
    store.upsert(["d1::c0001"], np.ones((1, 3)), [{"doc_id": "d1"}])
    assert uploaded[0]["id"] == doc_key("d1::c0001") and "::" not in uploaded[0]["id"]
    assert store.search(np.ones(3), 2, doc_ids=["d1"])[0].score == 0.8


def test_pgvector_adapter_with_fake_connection() -> None:
    log: list[tuple[str, Any]] = []

    class Cursor:
        def __enter__(self) -> Cursor:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def execute(self, sql: str, params: Any = None) -> None:
            log.append((sql, params))

        def executemany(self, sql: str, rows: Any) -> None:
            log.append((sql, rows))

        def fetchall(self) -> list[tuple[str, str, float]]:
            return [("d1::c0001", "d1", 0.7)]

    class Conn:
        def cursor(self) -> Cursor:
            return Cursor()

        def commit(self) -> None:
            log.append(("commit", None))

    with pytest.raises(ValueError):
        PgVectorStore(conn=Conn(), table="bad; drop table x")
    store = PgVectorStore(conn=Conn(), dim=3)
    store.create_schema()
    assert "vector(3)" in log[0][0]
    store.upsert(["d1::c0001"], np.ones((1, 3)), [{"doc_id": "d1"}])
    assert log[2][1] == [("d1::c0001", "d1", to_literal(np.ones(3)))]
    hits = store.search(np.ones(3), 4, doc_ids=["d1"])
    sql, params = log[-1]
    assert "<=>" in sql and params == [to_literal(np.ones(3)), ["d1"], 4]
    assert hits[0].id == "d1::c0001"
