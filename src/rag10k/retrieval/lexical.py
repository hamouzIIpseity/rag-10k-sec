"""Recherche lexicale BM25, avec stemming.

Le stemming (PorterStemmer) ramène "revenue" et "revenues" au même token.
Sans lui, BM25 rate des correspondances évidentes pour un humain (voir
docs/JOURNAL.md, itération 14).
"""

import re

from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi

_stemmer = PorterStemmer()


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stemmer.stem(w) for w in words]


class BM25Index:
    """Index BM25 en mémoire sur une liste de chunks.

    À ~2 500 chunks, tout garder en mémoire est trivial. À plus grande
    échelle, on passerait par un moteur dédié (vecteurs sparse Qdrant, etc.).
    """

    def __init__(self, chunks: list[dict]):
        self.chunks: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self._bm25: BM25Okapi | None = None
        self.add(chunks)

    def add(self, new_chunks: list[dict]) -> None:
        """Ajoute des chunks et reconstruit l'index (un chunk_id existant est remplacé)."""
        for chunk in new_chunks:
            self.by_id[chunk["chunk_id"]] = chunk
        self.chunks = list(self.by_id.values())
        self._bm25 = (
            BM25Okapi([tokenize(c["content"]) for c in self.chunks]) if self.chunks else None
        )

    def search(self, query: str, top_k: int, ticker: str | None = None) -> list[str]:
        """chunk_id classés du plus au moins pertinent."""
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        indices = range(len(scores))
        if ticker:
            indices = [i for i in indices if self.chunks[i]["ticker"] == ticker]
        ranked = sorted(indices, key=lambda i: scores[i], reverse=True)
        return [self.chunks[i]["chunk_id"] for i in ranked[:top_k]]
