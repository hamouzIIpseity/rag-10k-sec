"""Ajout de documents depuis l'interface, sans relancer le pipeline.

- `ingest_company_from_sec()` : télécharge le dernier 10-K d'un ticker absent.
- `ingest_uploaded_file()` : parse un fichier fourni (HTML, TXT ; PDF et DOCX
  avec l'extra `docs`) et le range sous un ticker choisi.

Le nouveau contenu suit le même traitement que le pipeline : chunking,
résumés de tableaux, embeddings dans Qdrant. Il est aussi ajouté à l'index
BM25 du retriever déjà chargé, et à `all_chunks.jsonl` pour survivre à un
redémarrage.
"""

import tempfile
from pathlib import Path

from rag10k.indexing.chunking import build_chunks_from_document
from rag10k.indexing.qdrant_index import upsert_chunks
from rag10k.ingestion.download import download_filing, existing_filings, find_cik
from rag10k.ingestion.parse import elements_to_dicts
from rag10k.store import replace_document


def _partition(path: Path) -> list:
    try:
        from unstructured.partition.auto import partition

        return partition(filename=str(path))
    except ImportError as error:
        raise RuntimeError("Ce format demande l'extra `docs` : `uv sync --extra docs`.") from error


def _add_document(elements: list[dict], source_file: str, retriever) -> list[dict]:
    chunks = build_chunks_from_document(elements, settings=retriever.settings)
    upsert_chunks(chunks, retriever.embedding_model, retriever.qdrant, retriever.settings)
    retriever.add_chunks(chunks)
    replace_document(retriever.settings.chunks_path, source_file, chunks)
    return chunks


def ingest_company_from_sec(ticker: str, retriever) -> dict:
    """Ajoute le dernier 10-K d'un ticker. Ne fait rien si le ticker est déjà indexé."""
    ticker = ticker.upper().strip()
    if any(c["ticker"] == ticker for c in retriever.chunks):
        return {"ticker": ticker, "n_chunks": 0, "skipped": True}

    info = find_cik(ticker, retriever.settings)
    if not info:
        raise ValueError(f"Ticker '{ticker}' introuvable sur SEC EDGAR.")

    filepath = download_filing(ticker, info["cik"], retriever.settings)
    if filepath is None:
        filepath = next(reversed(existing_filings(retriever.settings.raw_dir, ticker)), None)
    if filepath is None:
        raise ValueError(f"Aucun 10-K trouvé pour '{ticker}'.")

    elements = elements_to_dicts(_partition(filepath), ticker, filepath.name)
    chunks = _add_document(elements, filepath.name, retriever)

    # Sans alias, le filtre par entreprise ne reconnaîtrait jamais ce ticker
    # dans les questions (bug vu en ajoutant META et GOOGL).
    name = info["name"].lower()
    retriever.companies.register(ticker, [name, name.split(",")[0].split()[0]])
    return {"ticker": ticker, "filename": filepath.name, "n_chunks": len(chunks), "skipped": False}


def ingest_uploaded_file(file_bytes: bytes, filename: str, ticker: str, retriever) -> dict:
    """Ajoute un fichier fourni par l'utilisateur sous le ticker donné."""
    ticker = ticker.upper().strip()
    suffix = Path(filename).suffix or ".txt"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)
    try:
        elements = elements_to_dicts(_partition(tmp_path), ticker, filename)
        chunks = _add_document(elements, filename, retriever)
        retriever.companies.register(ticker, [ticker.lower()])
    finally:
        tmp_path.unlink(missing_ok=True)
    return {"ticker": ticker, "filename": filename, "n_chunks": len(chunks)}
