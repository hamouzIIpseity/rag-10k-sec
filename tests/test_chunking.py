from rag10k.indexing.chunking import (
    build_chunks_from_document,
    clean_caption,
    html_table_to_text,
    llm_table_caption,
)

TABLE_HTML = """
<table>
<tr><td></td><td>2025</td><td></td><td>2024</td></tr>
<tr><td>Total net sales</td><td>$</td><td>416,161</td><td>6</td><td>%</td>
    <td>$</td><td>391,035</td></tr>
<tr><td>Some note without numbers</td></tr>
</table>
"""


def test_caption_with_any_digit_is_rejected():
    assert clean_caption("Ce tableau présente le revenue de 2024.") == ""
    assert clean_caption("Revenue was $60.9 billion") == ""
    assert clean_caption('"Ce tableau présente le revenue et la marge brute."') == (
        "Ce tableau présente le revenue et la marge brute."
    )


def test_llm_caption_guard_and_failure(monkeypatch):
    import rag10k.indexing.chunking as chunking

    monkeypatch.setattr(chunking, "ollama_chat", lambda *a, **k: "Revenue of $215.9 million")
    assert llm_table_caption("Item 8.", "Revenue — 2024: 60,922") == ""

    def boom(*a, **k):
        raise ConnectionError("ollama down")

    monkeypatch.setattr(chunking, "ollama_chat", boom)
    assert llm_table_caption("Item 8.", "Revenue — 2024: 60,922") == ""


def test_table_values_are_paired_with_years_and_growth_rates_dropped():
    text = html_table_to_text(TABLE_HTML)
    assert "Total net sales — 2025: 416,161, 2024: 391,035" in text
    assert "Some note without numbers" in text


def _element(kind, text, **metadata):
    return {
        "type": kind,
        "text": text,
        "metadata": {"source_ticker": "AAPL", "source_file": "AAPL_10K_2025.htm", **metadata},
    }


def test_tables_stay_whole_and_ids_are_unique_per_document():
    long_text = "Apple designs phones. " * 120  # > 1000 caractères -> plusieurs chunks
    elements = [
        _element("NarrativeText", "Intro text."),
        _element("UncategorizedText", "Item 8. Financial Statements"),
        _element("NarrativeText", long_text),
        _element("Table", "raw", text_as_html=TABLE_HTML),
    ]
    chunks = build_chunks_from_document(elements, caption_table=lambda s, t: "Résumé sûr")
    tables = [c for c in chunks if c["type"] == "table"]
    texts = [c for c in chunks if c["type"] == "text" and c["section_title"].startswith("Item 8")]

    assert len(tables) == 1 and "416,161" in tables[0]["content"]
    assert tables[0]["caption"] == "Résumé sûr"
    assert len(texts) >= 2
    assert all(c["content"].startswith("[Section: Item 8. Financial Statements]") for c in texts)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("AAPL_10K_2025_") for i in ids)
