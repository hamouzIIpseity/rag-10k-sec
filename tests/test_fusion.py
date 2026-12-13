from rag10k.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_favours_documents_ranked_in_several_lists():
    dense = ["a", "b", "c"]
    bm25 = ["c", "d", "b"]
    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    # b et c apparaissent dans les deux listes : ils passent devant a et d.
    assert set(fused[:2]) == {"b", "c"}
    assert fused[0] == "c"  # rangs 2 et 0, contre 1 et 2 pour b
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_score_uses_rank_only():
    assert reciprocal_rank_fusion([["x", "y"]]) == ["x", "y"]
    assert reciprocal_rank_fusion([]) == []
