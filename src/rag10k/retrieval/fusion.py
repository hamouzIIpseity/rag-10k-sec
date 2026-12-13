"""Fusion de classements par Reciprocal Rank Fusion (RRF)."""


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[str]:
    """Fusionne plusieurs listes classées en une seule.

    Les scores dense (cosinus) et BM25 ne sont pas sur la même échelle. RRF
    ne regarde que le rang : score = somme sur les listes de 1 / (k + rang).
    Un document bien classé dans plusieurs listes passe devant.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: scores[d], reverse=True)
