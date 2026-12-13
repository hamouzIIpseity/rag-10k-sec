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


class _Fake:
    def __init__(self, label):
        self.label = label

    def predict(self, questions):
        return [self.label for _ in questions]


def test_policies_combine_classifier_and_heuristic():
    from rag10k.routing.router import route_complexity

    comparison = "Is NVIDIA more profitable than Meta?"  # 2 entreprises
    fact = "What was Apple's revenue in 2025?"
    assert route_complexity(comparison, "ml", _Fake("simple")) == "simple"
    assert route_complexity(comparison, "heuristic", None) == "complex"
    assert route_complexity(comparison, "ml+heuristic", _Fake("simple")) == "complex"
    assert route_complexity(fact, "ml+heuristic", _Fake("simple")) == "simple"
    assert route_complexity(fact, "ml+heuristic", _Fake("complex")) == "complex"


def test_router_eval_score_counts_errors_and_cost():
    from rag10k.evaluation.router_eval import score

    m = score(["simple", "complex", "complex"], ["complex", "simple", "complex"], 0.001)
    assert m["complex_sent_local"] == 1 and m["simple_sent_cloud"] == 1
    assert m["cost_per_1000_usd"] == round(1000 * 2 / 3 * 0.001, 4)
