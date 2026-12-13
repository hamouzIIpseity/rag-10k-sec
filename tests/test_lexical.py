from rag10k.retrieval.lexical import BM25Index, tokenize


def test_tokenize_lowercases_and_stems_plurals():
    assert tokenize("Revenues") == tokenize("revenue") == ["revenu"]
    assert tokenize("Net SALES, 2024") == ["net", "sale", "2024"]


def _chunk(cid, ticker, content):
    return {"chunk_id": cid, "ticker": ticker, "content": content}


def test_bm25_finds_plural_form_and_respects_ticker_filter():
    index = BM25Index(
        [
            _chunk("a1", "AAPL", "Total net sales by category"),
            _chunk("n1", "NVDA", "Revenue by segment for fiscal year"),
            _chunk("n2", "NVDA", "Employees and offices"),
            _chunk("m1", "MSFT", "Revenue of the cloud segment"),
            _chunk("m2", "MSFT", "Risk factors and competition"),
            _chunk("t1", "TSLA", "Vehicle deliveries"),
        ]
    )
    assert index.search("revenues", top_k=1, ticker="NVDA") == ["n1"]
    assert set(index.search("revenues", top_k=2)) == {"n1", "m1"}


def test_bm25_add_replaces_existing_chunk_id():
    index = BM25Index([_chunk("x", "AAPL", "old text")])
    index.add([_chunk("x", "AAPL", "new text"), _chunk("y", "AAPL", "other")])
    assert len(index.chunks) == 2
    assert index.by_id["x"]["content"] == "new text"
