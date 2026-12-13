"""Métriques de retrieval, sans LLM juge.

Pour chaque question on connaît les chunks "or" (gold) : ceux qui
contiennent la réponse. On compare la liste classée renvoyée par le
retrieval à cet ensemble.

- hit@k : au moins un chunk or dans les k premiers (0 ou 1) ;
- recall@k : part des chunks or retrouvés dans les k premiers ;
- MRR : 1 / rang du premier chunk or (0 s'il n'apparaît pas) ;
- value@k (questions chiffrées) : le chiffre attendu, au format du 10-K,
  apparaît dans le texte d'un des k premiers chunks.
"""

import re
from collections.abc import Iterable
from statistics import mean


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return float(any(cid in gold for cid in ranked[:k]))


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(gold.intersection(ranked[:k])) / len(gold)


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for rank, cid in enumerate(ranked, 1):
        if cid in gold:
            return 1.0 / rank
    return 0.0


def value_at_k(ranked_texts: list[str], pattern: re.Pattern, k: int) -> float:
    return float(any(pattern.search(text) for text in ranked_texts[:k]))


def summarize(rows: Iterable[dict], keys: list[str]) -> dict[str, float]:
    """Moyenne de chaque métrique sur les lignes qui l'ont (value@k : chiffrées seulement)."""
    rows = list(rows)
    out: dict[str, float] = {"n": len(rows)}
    for key in keys:
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key] = mean(values) if values else float("nan")
    return out
