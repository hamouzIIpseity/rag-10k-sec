"""Routeur de LLM : modèle local (gratuit) ou cloud (payant) selon la difficulté.

Méthode principale : le classifieur TF-IDF + régression logistique entraîné par
`rag10k train-router`. S'il n'existe pas ou ne se charge pas, une heuristique
par mots-clés prend le relais. `route_question()` a la même sortie dans les
deux cas.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rag10k.companies import CompanyAliases
from rag10k.config import get_settings

# Mots qui signalent une comparaison, un calcul ou un raisonnement.
COMPLEX_KEYWORDS = [
    "compare",
    "comparison",
    "versus",
    " vs ",
    "trend",
    "growth rate",
    "calculate",
    "why",
    "analyze",
    "analysis",
    "explain",
    "difference between",
    "correlation",
    "predict",
    "forecast",
]

# Tarifs indicatifs de GPT-4o-mini (USD pour 1000 tokens), pour l'affichage du coût.
CLOUD_COST_PER_1K_INPUT_TOKENS = 0.00015
CLOUD_COST_PER_1K_OUTPUT_TOKENS = 0.0006

LOCAL_MODEL_NAME = "Llama 3 (local, gratuit)"
CLOUD_MODEL_NAME = "GPT-4o-mini (cloud, payant)"


@dataclass(frozen=True)
class RoutingDecision:
    complexity: str  # "simple" ou "complex"
    is_cloud: bool
    model_name: str
    reasoning: str
    method: str  # "ml" ou "heuristic"


@lru_cache(maxsize=4)
def load_classifier(path: Path):
    """Charge le classifieur entraîné, ou None s'il manque ou est illisible."""
    if not path.exists():
        return None
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        return None


def heuristic_complexity(question: str, companies: CompanyAliases | None = None) -> str:
    companies = companies or CompanyAliases()
    lowered = question.lower()
    if any(keyword in lowered for keyword in COMPLEX_KEYWORDS):
        return "complex"
    if len(companies.mentioned(question)) >= 2:
        return "complex"
    if len(question.split()) > 25:
        return "complex"
    return "simple"


def estimate_complexity(question: str, classifier=None, use_ml: bool = True) -> tuple[str, str]:
    """Retourne (complexité, méthode)."""
    settings = get_settings()
    if use_ml and classifier is None:
        classifier = load_classifier(settings.router_model_path)
    if use_ml and classifier is not None:
        prediction = classifier.predict([question])[0]
        return ("complex" if prediction == "complex" else "simple"), "ml"
    return heuristic_complexity(question, CompanyAliases(settings.aliases_path)), "heuristic"


def estimate_tokens(text: str) -> int:
    """Approximation : nombre de mots x 1,3 (assez proche pour de l'anglais)."""
    return int(len(text.split()) * 1.3)


def estimate_cost(is_cloud: bool, input_tokens: int, output_tokens: int) -> float:
    if not is_cloud:
        return 0.0
    cost = (input_tokens / 1000) * CLOUD_COST_PER_1K_INPUT_TOKENS
    cost += (output_tokens / 1000) * CLOUD_COST_PER_1K_OUTPUT_TOKENS
    return round(cost, 6)


def route_question(
    question: str, force_local: bool = False, use_ml: bool = True
) -> RoutingDecision:
    complexity, method = estimate_complexity(question, use_ml=use_ml)
    method_label = (
        "classifieur ML (TF-IDF + régression logistique)"
        if method == "ml"
        else "heuristique par mots-clés (classifieur absent)"
    )
    is_cloud = complexity == "complex"
    if is_cloud and force_local:
        return RoutingDecision(
            complexity=complexity,
            is_cloud=False,
            model_name=LOCAL_MODEL_NAME,
            reasoning=f"Jugée complexe par {method_label}, mais le mode local est forcé.",
            method=method,
        )
    reasoning = (
        f"Jugée complexe par {method_label} -> modèle cloud."
        if is_cloud
        else f"Jugée simple par {method_label} -> modèle local."
    )
    return RoutingDecision(
        complexity=complexity,
        is_cloud=is_cloud,
        model_name=CLOUD_MODEL_NAME if is_cloud else LOCAL_MODEL_NAME,
        reasoning=reasoning,
        method=method,
    )
