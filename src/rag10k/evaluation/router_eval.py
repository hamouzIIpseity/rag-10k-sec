"""Le routeur sur des questions réalistes, écrites et étiquetées à la main.

Le classifieur obtient 0.97 sur son propre split, mais ce split vient des
mêmes prompts Llama 3 que son entraînement. `eval/router_questions.jsonl`
contient 40 questions comme un utilisateur les poserait : un fait,
une comparaison entre entreprises, une tendance sur plusieurs années, un
"pourquoi". Simple = un fait, une entreprise ; le reste est complexe.

Coût : chaque question envoyée au cloud coûte le prix GPT-4o-mini d'un
prompt RAG moyen (tokens mesurés dans `eval/cache/answers.jsonl`). Aucun LLM
n'est appelé.
"""

import json
from collections.abc import Callable
from pathlib import Path
from statistics import mean

from rag10k.companies import CompanyAliases
from rag10k.config import Settings, get_settings
from rag10k.evaluation.dataset import EVAL_DIR
from rag10k.evaluation.retrieval_eval import RESULTS_DIR
from rag10k.routing.router import (
    POLICIES,
    estimate_cost,
    estimate_tokens,
    heuristic_complexity,
    load_classifier,
    route_complexity,
)

ROUTER_QUESTIONS = EVAL_DIR / "router_questions.jsonl"
ANSWER_CACHE = EVAL_DIR / "cache" / "answers.jsonl"
LABELS = ("simple", "complex")


def load_router_questions(path: Path = ROUTER_QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def mean_tokens(path: Path = ANSWER_CACHE) -> tuple[int, int]:
    """Tokens d'entrée (mesurés par Ollama) et de sortie (estimés) d'une réponse RAG."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    prompt = [r["prompt_tokens"] for r in records if r.get("prompt_tokens")]
    output = [estimate_tokens(r["answer"]) for r in records]
    return round(mean(prompt)), round(mean(output))


def score(labels: list[str], predicted: list[str], cost_per_cloud: float) -> dict:
    confusion = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(labels, predicted, strict=True):
        confusion[t][p] += 1
    n = len(labels)
    cloud = sum(p == "complex" for p in predicted)
    return {
        "accuracy": sum(t == p for t, p in zip(labels, predicted, strict=True)) / n,
        "confusion": confusion,  # lignes = vrai, colonnes = prédit
        "complex_sent_local": confusion["complex"]["simple"],
        "simple_sent_cloud": confusion["simple"]["complex"],
        "cloud_share": cloud / n,
        "cost_per_1000_usd": round(1000 * cloud / n * cost_per_cloud, 4),
    }


def run_router_eval(settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    questions = load_router_questions()
    classifier = load_classifier(settings.router_model_path)
    if classifier is None:
        raise FileNotFoundError("classifieur absent : lancer `uv run rag10k train-router`")
    companies = CompanyAliases(settings.aliases_path)
    tokens_in, tokens_out = mean_tokens()
    per_cloud = estimate_cost(True, tokens_in, tokens_out)

    policies: dict[str, Callable[[str], str]] = {
        "all_local": lambda q: "simple",
        "all_cloud": lambda q: "complex",
        "heuristic": lambda q: heuristic_complexity(q, companies),
        **{
            name: (lambda q, name=name: route_complexity(q, name, classifier, companies))
            for name in POLICIES
            if name != "heuristic"
        },
    }
    labels = [q["label"] for q in questions]
    results = {
        "questions": len(questions),
        "tokens_per_question": {"input": tokens_in, "output": tokens_out},
        "cloud_cost_per_question_usd": per_cloud,
        "policies": {},
        "rows": [],
    }
    predictions = {name: [fn(q["question"]) for q in questions] for name, fn in policies.items()}
    for name, predicted in predictions.items():
        results["policies"][name] = score(labels, predicted, per_cloud)
    for i, q in enumerate(questions):
        results["rows"].append({**q, **{name: p[i] for name, p in predictions.items()}})
    return results


DESCRIPTIONS = {
    "all_local": "Tout en local",
    "all_cloud": "Tout au cloud",
    "heuristic": "Heuristique (mots-clés, 2+ entreprises)",
    "ml": "Classifieur seul (TF-IDF + rég. logistique)",
    "ml+heuristic": "Classifieur, complexe si l'heuristique le dit",
}


def write_results(results: dict, name: str = "router") -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    all_cloud = results["policies"]["all_cloud"]["cost_per_1000_usd"]
    t = results["tokens_per_question"]
    lines = [
        "# Routeur — questions réalistes",
        "",
        f"{results['questions']} questions écrites à la main (`eval/router_questions.jsonl`). "
        f"Coût cloud d'une question : {t['input']} tokens d'entrée et {t['output']} de sortie "
        f"au tarif GPT-4o-mini, soit ${results['cloud_cost_per_question_usd']}.",
        "",
        "| Politique | Exactitude | Complexes envoyées en local | Simples envoyées au cloud "
        "| Part cloud | Coût / 1000 questions | vs tout cloud |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, m in results["policies"].items():
        ratio = m["cost_per_1000_usd"] / all_cloud if all_cloud else 0
        lines.append(
            f"| {DESCRIPTIONS[key]} | {100 * m['accuracy']:.0f} % | {m['complex_sent_local']} | "
            f"{m['simple_sent_cloud']} | {100 * m['cloud_share']:.0f} % | "
            f"${m['cost_per_1000_usd']:.3f} | {100 * ratio:.0f} % |"
        )
    lines += ["", "Erreurs par type de question (complexes envoyées en local / simples au cloud) :"]
    lines += ["", "| Type | n | " + " | ".join(DESCRIPTIONS[k] for k in POLICIES) + " |"]
    lines += ["|---|---|" + "---|" * len(POLICIES)]
    kinds = sorted({r["kind"] for r in results["rows"]})
    for kind in kinds:
        rows = [r for r in results["rows"] if r["kind"] == kind]
        errs = [sum(r[k] != r["label"] for r in rows) for k in POLICIES]
        lines.append(f"| {kind} | {len(rows)} | " + " | ".join(str(e) for e in errs) + " |")
    lines.append("")
    (RESULTS_DIR / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    return path
