from rag10k.companies import CompanyAliases
from rag10k.config import get_settings
from rag10k.retrieval.hybrid import HybridRetriever, RetrievalConfig, parse_rewrite
from rag10k.retrieval.lexical import BM25Index

CHUNKS = [
    {"chunk_id": "a1", "ticker": "AAPL", "content": "Apple total net sales were large"},
    {"chunk_id": "a2", "ticker": "AAPL", "content": "Apple risk factors and competition"},
    {"chunk_id": "m1", "ticker": "MSFT", "content": "Microsoft total net sales revenue"},
]


def fake_retriever(dense_ids, rewrite="net sales revenue total"):
    """Un HybridRetriever sans modèles : dense, reranker et LLM remplacés."""
    r = HybridRetriever.__new__(HybridRetriever)
    r.settings = get_settings()
    r.bm25 = BM25Index(CHUNKS)
    r.companies = CompanyAliases()
    r.last_rewritten_query = None
    r.calls = []
    r.dense_search = lambda q, k, ticker=None: [
        cid for cid in dense_ids if ticker is None or r.bm25.by_id[cid]["ticker"] == ticker
    ]
    r.rewrite_query = lambda q: r.calls.append(q) or rewrite
    r.rerank = lambda q, ids, k: [
        {**r.bm25.by_id[cid], "rerank_score": float(-i)} for i, cid in enumerate(reversed(ids))
    ][:k]
    return r


def test_stages_can_be_switched_off():
    r = fake_retriever(["m1", "a2"])
    dense_only = RetrievalConfig(bm25=False, company_filter=False, rerank=False, rewrite=False)
    assert [cid for cid, _ in r.rank("Apple net sales", dense_only, "AAPL")] == ["m1", "a2"]
    assert r.calls == []

    filtered = RetrievalConfig(bm25=False, rerank=False, rewrite=False)
    assert [cid for cid, _ in r.rank("Apple net sales", filtered, "AAPL")] == ["a2"]

    with_rewrite = RetrievalConfig(dense=False, rerank=False)
    ranked = r.rank("Apple net sales", with_rewrite, "AAPL")
    assert r.calls == ["Apple net sales"]
    assert r.last_rewritten_query == "net sales revenue total"
    assert {cid for cid, _ in ranked} == {"a1", "a2"}
    assert all(score is None for _, score in ranked)


def test_rerank_scores_are_kept_and_search_returns_top_k():
    r = fake_retriever(["a1", "a2"])
    results = r.search("What were Apple's net sales?", top_k=1, rewrite=False)
    assert len(results) == 1
    assert results[0]["ticker"] == "AAPL"
    assert isinstance(results[0]["rerank_score"], float)


def test_parse_rewrite_strips_label_and_quotes():
    assert parse_rewrite('"Mots-clés : Apple net sales"', "q") == "Apple net sales"
    assert parse_rewrite("   ", "question") == "question"
