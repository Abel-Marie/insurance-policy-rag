from __future__ import annotations

import numpy as np
import pytest

from insurance_policy_rag.index.local_store import LocalVectorStore
from insurance_policy_rag.retrieve.bm25 import BM25
from insurance_policy_rag.retrieve.embeddings import LsaEmbedder, SentenceTransformerEmbedder
from insurance_policy_rag.retrieve.hybrid import HybridRetriever, rrf_fuse
from insurance_policy_rag.retrieve.query_rewrite import analyze, extract_slots
from insurance_policy_rag.retrieve.rerank import CrossEncoderReranker, table_slot_match
from insurance_policy_rag.text import label_matches


def test_bm25_prefers_matching_and_rarer_terms() -> None:
    docs = [["surrender", "charge", "year"], ["grace", "period"], ["charge", "fee", "charge"]]
    bm = BM25(docs)
    top = bm.top_k(["surrender", "charge"], 3)
    assert top[0][0] == 0
    assert bm.idf_of("surrender") > bm.idf_of("charge")
    assert bm.top_k(["unknown"], 3) == []


def test_rrf_fusion() -> None:
    fused = rrf_fuse([[1, 2, 3], [3, 1]], k=60)
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert max(fused, key=lambda i: fused[i]) == 1


def test_lsa_embedder_similarity() -> None:
    texts = [
        "surrender charge schedule contract year",
        "surrender charges by contract years",
        "grace period for late premium payment",
        "policy loan interest rate",
    ]
    emb = LsaEmbedder(dim=3)
    emb.fit(texts)
    E = emb.encode(texts)
    assert E.shape == (4, 3)
    assert E[0] @ E[1] > E[0] @ E[2]


def test_local_store_search_and_filter() -> None:
    store = LocalVectorStore()
    store.upsert(["a", "b"], np.eye(2), [{"doc_id": "d1"}, {"doc_id": "d2"}])
    assert [h.id for h in store.search(np.array([1.0, 0.1]), 2)] == ["a", "b"]
    assert [h.id for h in store.search(np.array([1.0, 0.0]), 2, doc_ids=["d2"])] == ["b"]
    store.upsert(["a"], np.array([[0.0, 1.0]]), [{"doc_id": "d1"}])
    assert store.search(np.array([0.0, 1.0]), 1)[0].id in {"a", "b"}
    assert len(store.ids) == 2


def test_label_and_slot_matching() -> None:
    assert label_matches("3", 3) is True
    assert label_matches("65-69", 67) is True
    assert label_matches("8 and later", 9) is True
    assert label_matches("75 and older", 70) is False
    assert label_matches("Return of Premium", 3) is None
    table = "| Contract Year | Charge |\n|---|---|\n| 1 | 7% |\n| 2 | 6% |"
    assert table_slot_match(table, {"year": 2}) == 1.0
    assert table_slot_match(table, {"year": 5}) == 0.0
    assert extract_slots("in the third contract year at age 67") == {"year": 3, "age": 67}
    assert extract_slots("a 72-year-old buyer in policy year seven") == {"year": 7, "age": 72}


def test_query_analysis(retriever: HybridRetriever) -> None:
    lex = retriever.lexicon
    a = analyze(
        "Which has the longer free look period, the Horizon VA or the Summit Choice VA?", lex
    )
    assert a.kind == "comparison"
    assert [s.subject.entity.name for s in a.subqueries if s.subject] == [
        "Horizon Variable Annuity",
        "Summit Choice Variable Annuity",
    ]
    assert a.subqueries[0].terms == ["free", "look"]  # "period" is a generic head noun
    a = analyze(
        "Since the Horizon Variable Annuity has no surrender charge in year 3, "
        "how much can I withdraw?",
        lex,
    )
    assert a.premise == "the Horizon Variable Annuity has no surrender charge in year 3"
    assert a.main.startswith("How much")
    assert a.subject is not None and a.subject.entity.kind == "product"
    a = analyze("For the Atlas VUL, what is the grace period and what is the premium load?", lex)
    assert a.kind == "conjunction" and len(a.subqueries) == 2
    assert analyze("Should I move my IRA into the Horizon VA?", lex).out_of_scope
    assert not analyze("What is the free look period for the Horizon VA?", lex).out_of_scope
    assert (
        "withdrawal charge"
        in analyze("surrender charge for SteadyRate 5", lex).subqueries[0].retrieval_text
    )


def test_table_question_retrieves_the_schedule(retriever: HybridRetriever) -> None:
    res = retriever.retrieve(
        "What surrender charge applies in contract year 3 of the Horizon Variable Annuity?"
    )
    top = res.merged[0].chunk
    assert top.doc_id == "aur-va-horizon"
    assert top.kind == "table"
    assert "| 3 | 6% |" in top.text
    assert len(res.merged) == 8
    assert res.parents[0].parent_id == top.parent_id


def test_comparison_covers_both_documents(retriever: HybridRetriever) -> None:
    res = retriever.retrieve("Compare the grace periods of Sentinel Term 20 and Compass Term 30.")
    docs = [c.chunk.doc_id for c in res.merged[:2]]
    assert set(docs) == {"aur-tl-sentinel", "hal-tl-compass"}


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_first_stage_modes(retriever: HybridRetriever, mode: str) -> None:
    res = retriever.retrieve(
        "What is the grace period of the Atlas Variable Universal Life?", mode=mode, rerank=False
    )
    assert res.merged
    assert any(c.chunk.doc_id == "hal-vul-atlas" for c in res.merged)


def test_neural_adapters_accept_injected_models(retriever: HybridRetriever) -> None:
    class FakeST:
        def get_sentence_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
            return np.array([[len(t), 1.0] for t in texts])

    emb = SentenceTransformerEmbedder(model=FakeST())
    assert emb.encode(["a", "bb"]).shape == (2, 2)

    class FakeCE:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [float("grace" in p[1].lower()) for p in pairs]

    analysis = analyze("What is the grace period of the Atlas VUL?", retriever.lexicon)
    cands = retriever.candidates(analysis.subqueries[0].retrieval_text)
    ranked = CrossEncoderReranker(model=FakeCE()).rerank(analysis.subqueries[0], cands)
    assert "grace" in ranked[0].chunk.index_text.lower()
