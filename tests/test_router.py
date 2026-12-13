from rag10k.routing.router import estimate_cost, heuristic_complexity, route_question


def test_heuristic_flags_comparisons_and_reasoning():
    assert heuristic_complexity("What was Apple's revenue in 2025?") == "simple"
    assert heuristic_complexity("Why did Tesla's margins fall?") == "complex"
    assert heuristic_complexity("Apple and Microsoft R&D spending") == "complex"
    assert heuristic_complexity(" ".join(["word"] * 30)) == "complex"


def test_route_without_classifier_uses_heuristic():
    decision = route_question("Compare Nvidia and Google revenue", use_ml=False)
    assert decision.method == "heuristic"
    assert decision.is_cloud and decision.complexity == "complex"


def test_force_local_keeps_complexity_but_stays_local():
    decision = route_question("Compare Nvidia and Google revenue", force_local=True, use_ml=False)
    assert decision.complexity == "complex"
    assert not decision.is_cloud


def test_missing_classifier_file_falls_back_to_heuristic():
    # Le dossier data/ du test est vide : pas de classifieur entraîné.
    assert route_question("What was Apple's revenue?").method == "heuristic"


def test_cost_is_zero_locally():
    assert estimate_cost(False, 10_000, 1_000) == 0.0
    assert estimate_cost(True, 1000, 1000) == 0.00075
