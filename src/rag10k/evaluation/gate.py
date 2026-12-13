"""Garde-fou de qualité pour l'intégration continue : `uv run rag10k eval gate`.

Sans LLM ni secret : toutes les sorties de Llama 3 viennent des caches
versionnés (`eval/cache/`). Il faut Qdrant et `data/chunks/all_chunks.jsonl`.

1. Retrieval : hit@5 du pipeline corrigé sur le split test, comparé à un seuil.
2. Réponses et agent : les tableaux de test sont recalculés depuis les caches
   et comparés aux résultats versionnés (`eval/results/*_test.json`).

Une entrée absente d'un cache déclenche un appel à Ollama, qui échoue en CI :
le contexte envoyé au LLM a changé, donc les chiffres publiés ne tiennent plus.
"""

import json

from rag10k.evaluation import answer_eval, retrieval_eval
from rag10k.evaluation.retrieval_eval import BASELINE, BEST, RESULTS_DIR, VARIANTS

# Mesuré : 0,735 (36 questions sur 49). Le seuil tolère une question perdue
# (35/49 = 0,714) et échoue à deux (34/49 = 0,694).
MIN_HIT_AT_5 = 0.70
SPLIT = "test"


def _committed(name: str) -> dict:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _same(recomputed: dict, name: str) -> bool:
    # Même passage par JSON que `write_results`, pour comparer des types identiques.
    fresh = json.loads(json.dumps(recomputed, ensure_ascii=False))
    ok = fresh == _committed(name)
    print(f"{name}: {'identique' if ok else 'DIFFÉRENT'} des résultats versionnés")
    return ok


def run_gate(min_hit_at_5: float = MIN_HIT_AT_5) -> bool:
    retrieval = retrieval_eval.run_variants([VARIANTS[BEST]], SPLIT)
    hit5 = retrieval["variants"][0]["summary"]["all"]["hit@5"]
    retrieval_ok = hit5 >= min_hit_at_5
    print(f"retrieval {BEST} : hit@5 {hit5:.3f} (seuil {min_hit_at_5:.2f})")

    answers_ok = _same(answer_eval.run_answers([BASELINE, BEST], SPLIT), f"answers_{SPLIT}")
    agent_ok = _same(answer_eval.run_answers([answer_eval.AGENT], SPLIT), f"agent_{SPLIT}")

    ok = retrieval_ok and answers_ok and agent_ok
    print("GATE OK" if ok else "GATE ÉCHEC")
    return ok
