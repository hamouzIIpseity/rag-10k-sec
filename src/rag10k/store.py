"""Lecture et écriture des chunks (`data/chunks/all_chunks.jsonl`).

C'est l'unique point d'accès au fichier, pour BM25 comme pour Qdrant. Les
doublons de `chunk_id` sont retirés à la lecture : la dernière version d'un
chunk gagne. Sans ça, un chunk présent deux fois compterait double dans BM25.
"""

import json
from collections.abc import Iterable
from pathlib import Path


def dedupe_chunks(chunks: Iterable[dict]) -> list[dict]:
    """Garde une seule version par `chunk_id` : la dernière, à la place de la première."""
    latest: dict[str, dict] = {}
    for chunk in chunks:
        latest[chunk["chunk_id"]] = chunk
    return list(latest.values())


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lance d'abord `rag10k chunk`.")
    with path.open(encoding="utf-8") as f:
        return dedupe_chunks(json.loads(line) for line in f if line.strip())


def save_chunks(path: Path, chunks: Iterable[dict]) -> int:
    """Réécrit le fichier entier, sans doublons. Retourne le nombre de chunks écrits."""
    unique = dedupe_chunks(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for chunk in unique:
            f.write(json.dumps(chunk) + "\n")
    tmp.replace(path)
    return len(unique)


def ten_k_ticker(source_file: str) -> str | None:
    """`AAPL_10K_2025-10-31.htm` -> "AAPL" ; None pour un autre document."""
    parts = Path(source_file).stem.split("_")
    return parts[0] if len(parts) == 3 and parts[1] == "10K" else None


def replace_document(path: Path, source_file: str, new_chunks: list[dict]) -> int:
    """Remplace tous les chunks d'un document source par `new_chunks`.

    Relancer le chunking d'un document ne crée donc jamais de doublons. Un
    10-K remplace aussi le 10-K précédent de la même entreprise : un seul
    10-K par entreprise dans l'index.
    """
    ticker = ten_k_ticker(source_file)
    existing = load_chunks(path) if path.exists() else []
    kept = [
        c
        for c in existing
        if c["source_file"] != source_file
        and (ticker is None or ten_k_ticker(c["source_file"]) != ticker)
    ]
    return save_chunks(path, [*kept, *new_chunks])
