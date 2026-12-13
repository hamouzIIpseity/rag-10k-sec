import json

from rag10k.store import dedupe_chunks, load_chunks, replace_document, save_chunks


def _c(cid, source="A.htm", content="x"):
    return {"chunk_id": cid, "source_file": source, "content": content}


def test_dedupe_keeps_last_version_at_first_position():
    chunks = [_c("1", content="old"), _c("2"), _c("1", content="new")]
    result = dedupe_chunks(chunks)
    assert [c["chunk_id"] for c in result] == ["1", "2"]
    assert result[0]["content"] == "new"


def test_load_dedupes_appended_duplicates(tmp_path):
    path = tmp_path / "all_chunks.jsonl"
    rows = [_c("1"), _c("2"), _c("1"), _c("2")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [c["chunk_id"] for c in load_chunks(path)] == ["1", "2"]


def test_replace_document_is_idempotent(tmp_path):
    path = tmp_path / "all_chunks.jsonl"
    save_chunks(path, [_c("a1", "A.htm"), _c("b1", "B.htm")])
    new = [_c("a1", "A.htm", "v2"), _c("a2", "A.htm", "v2")]
    replace_document(path, "A.htm", new)
    replace_document(path, "A.htm", new)
    chunks = load_chunks(path)
    assert sorted(c["chunk_id"] for c in chunks) == ["a1", "a2", "b1"]
    assert len(path.read_text().splitlines()) == 3


def test_replace_document_drops_chunks_no_longer_produced(tmp_path):
    path = tmp_path / "all_chunks.jsonl"
    save_chunks(path, [_c("a1"), _c("a2"), _c("a3")])
    replace_document(path, "A.htm", [_c("a1")])
    assert [c["chunk_id"] for c in load_chunks(path)] == ["a1"]
