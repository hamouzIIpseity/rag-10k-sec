"""Garde-fou de qualité pour l'intégration continue : `uv run rag10k eval gate`.

Sans LLM ni secret. Il faut Qdrant et `data/chunks/all_chunks.jsonl`.

1. Retrieval : hit@5 du pipeline corrigé (seule collection indexée) sur le
   split test, comparé à un seuil. Les reformulations viennent du cache.
2. Réponses et agent : chaque réponse publiée (`eval/results/*_test.json`)
   doit venir des caches versionnés de Llama 3 (`eval/cache/`), et sa note est
   recalculée contre la valeur XBRL de `eval/questions.jsonl`, de même que le
   résumé de chaque tableau. Aucun retrieval n'est rejoué : une égalité de
   score qui permute deux chunks ne fait pas appeler Ollama.
"""

import json

from rag10k.evaluation import retrieval_eval
from rag10k.evaluation.answer_eval import AGENT_CACHE, ANSWER_CACHE, summarize_rows
from rag10k.evaluation.cache import JsonlCache
from rag10k.evaluation.dataset import load_questions
from rag10k.evaluation.numbers import grade_numeric
from rag10k.evaluation.retrieval_eval import BEST, RESULTS_DIR, VARIANTS

# Mesuré : 0,735 (36 questions sur 49). Le seuil tolère une question perdue
# (35/49 = 0,714) et échoue à deux (34/49 = 0,694).
MIN_HIT_AT_5 = 0.70
SPLIT = "test"


def cached_answers() -> set[str]:
    answers = {r["answer"] for r in JsonlCache(ANSWER_CACHE)._data.values()}
    return answers | {r["text"] for r in JsonlCache(AGENT_CACHE)._data.values()}


def check_results(name: str, questions: dict[str, dict], cached: set[str]) -> list[str]:
    """Écarts entre un fichier de résultats publié et sa note recalculée."""
    results = json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    errors = []
    for system in results["systems"]:
        rows = system["rows"]
        if {r["id"] for r in rows} != set(questions):
            errors.append(f"{system['name']} : questions différentes de {SPLIT}")
            continue
        for r in rows:
            q = questions[r["id"]]
            grade = grade_numeric(r["answer"], q["value"], q["unit"])
            predicted = grade.predicted.text if grade.predicted else None
            if r["answer"] not in cached:
                errors.append(f"{system['name']}/{r['id']} : réponse absente des caches")
            if (grade.status, predicted, grade.any_match) != (
                r["status"],
                r["predicted"],
                r["any_match"],
            ):
                errors.append(f"{system['name']}/{r['id']} : note {grade.status} != {r['status']}")
        fresh = summarize_rows(rows)
        if any(system["summary"][k] != v for k, v in fresh.items()):
            errors.append(f"{system['name']} : résumé différent des lignes")
    print(f"{name}: {'cohérent' if not errors else 'INCOHÉRENT'} avec les caches et l'XBRL")
    for e in errors[:20]:
        print(f"  {e}")
    return errors


def run_gate(min_hit_at_5: float = MIN_HIT_AT_5) -> bool:
    questions = {q["id"]: q for q in load_questions(split=SPLIT) if q["type"] == "numeric"}
    cached = cached_answers()
    answers_ok = not check_results(f"answers_{SPLIT}", questions, cached)
    agent_ok = not check_results(f"agent_{SPLIT}", questions, cached)

    retrieval = retrieval_eval.run_variants([VARIANTS[BEST]], SPLIT)
    hit5 = retrieval["variants"][0]["summary"]["all"]["hit@5"]
    retrieval_ok = hit5 >= min_hit_at_5
    print(f"retrieval {BEST} : hit@5 {hit5:.3f} (seuil {min_hit_at_5:.2f})")

    ok = retrieval_ok and answers_ok and agent_ok
    print("GATE OK" if ok else "GATE ÉCHEC")
    return ok
