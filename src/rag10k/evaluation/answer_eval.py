"""Exactitude de bout en bout sur les questions chiffrées.

Pour chaque question : retrieval (une variante de `retrieval_eval`), prompt
du pipeline, réponse de Llama 3, puis extraction du montant et comparaison
avec la valeur XBRL (arrondi et unités normalisés, voir `numbers.py`).
Aucun LLM juge.

Trois issues : juste, faux, sans réponse ("le contexte ne le dit pas").
On note aussi si un chunk or était dans le contexte : une erreur avec le
bon chunk sous les yeux est une erreur de génération, sans lui une erreur
de retrieval.

Les réponses sont en cache (`eval/cache/answers.jsonl`), indexées par le
modèle et le prompt complet : changer le retrieval change le contexte,
donc régénère la réponse. La génération se fait à température 0 pour que
deux exécutions donnent le même chiffre ; le pipeline interactif garde la
température par défaut d'Ollama.

Le système évalué est un simple appel `answer(question) -> dict` : un
autre système (agent SQL, routeur...) peut être branché à la place.
"""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from rag10k.config import Settings, get_settings
from rag10k.evaluation.cache import JsonlCache, cache_key
from rag10k.evaluation.dataset import EVAL_DIR, load_questions
from rag10k.evaluation.numbers import grade_numeric
from rag10k.evaluation.retrieval_eval import (
    BEST,
    RESULTS_DIR,
    REWRITE_CACHE,
    VARIANTS,
    CachedRewriter,
    Variant,
    ensure_collection,
)
from rag10k.generation.pipeline import SYSTEM_PROMPT, build_user_prompt

ANSWER_CACHE = EVAL_DIR / "cache" / "answers.jsonl"
AGENT_CACHE = EVAL_DIR / "cache" / "agent.jsonl"
AGENT = "agent"  # nom du système agent SQL + RAG dans `--systems`
LLM_OPTIONS = {"temperature": 0}

AnswerFn = Callable[[dict], dict]  # question -> {"answer": str, "context_ids": [...], ...}


class RagSystem:
    """Le pipeline RAG avec une variante de retrieval donnée, Llama 3 en local."""

    def __init__(self, retriever, variant: Variant, base: Settings, cache: JsonlCache):
        self.retriever = retriever
        self.variant = variant
        self.settings = replace(base, **variant.settings)
        self.cache = cache
        self.calls = 0

    def __call__(self, question: dict) -> dict:
        from ollama import Client

        r = self.retriever
        r.settings = self.settings
        ticker = r.companies.single_ticker(question["question"])
        ranked = r.rank(question["question"], self.variant.config, ticker)
        chunks = r._top(ranked, self.settings.top_k)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question["question"], chunks)},
        ]
        model = self.settings.ollama_model
        key = cache_key(model, json.dumps(LLM_OPTIONS), json.dumps(messages, ensure_ascii=False))
        hit = self.cache.get(key)
        if hit is None:
            self.calls += 1
            response = Client(host=self.settings.ollama_host).chat(
                model=model, messages=messages, options=LLM_OPTIONS
            )
            hit = self.cache.put(
                key,
                {
                    "model": model,
                    "question": question["question"],
                    "answer": response["message"]["content"],
                    "prompt_tokens": response.get("prompt_eval_count"),
                },
            )
        return {
            "answer": hit["answer"],
            "context_ids": [c["chunk_id"] for c in chunks],
            "prompt_tokens": hit.get("prompt_tokens"),
        }


class CachedChat:
    """Llama 3 à température 0, chaque appel en cache (`eval/cache/agent.jsonl`)."""

    def __init__(self, settings: Settings, cache: JsonlCache):
        self.settings = settings
        self.cache = cache
        self.calls = 0

    def __call__(self, messages: list[dict]) -> str:
        from ollama import Client

        model = self.settings.ollama_model
        key = cache_key(model, json.dumps(LLM_OPTIONS), json.dumps(messages, ensure_ascii=False))
        hit = self.cache.get(key)
        if hit is None:
            self.calls += 1
            response = Client(host=self.settings.ollama_host).chat(
                model=model, messages=messages, options=LLM_OPTIONS
            )
            hit = self.cache.put(
                key, {"model": model, "messages": messages, "text": response["message"]["content"]}
            )
        return hit["text"]


class AgentSystem:
    """L'agent SQL + RAG ; le RAG de repli est la meilleure variante de retrieval."""

    def __init__(self, rag: RagSystem, chat: CachedChat):
        from rag10k.generation.agent import Agent

        self.rag, self.chat = rag, chat
        self.agent = Agent(chat, lambda q: rag({"question": q}), rag.settings)

    @property
    def calls(self) -> int:
        return self.rag.calls + self.chat.calls

    def __call__(self, question: dict) -> dict:
        res = self.agent.answer(question["question"])
        return {
            "answer": res.answer,
            "context_ids": res.context_ids,
            "tool": res.tool,
            "chosen_tool": res.choice.tool,
            "query": res.query,
            "fallback": res.fallback,
        }


def tool_choice_rows(questions: list[dict], agent) -> list[dict]:
    """Outil choisi pour chaque question : chiffrée -> sql, texte -> rag."""
    rows = []
    for q in questions:
        choice = agent.choose(q["question"])
        expected = "sql" if q["type"] == "numeric" else "rag"
        rows.append(
            {
                "id": q["id"],
                "type": q["type"],
                "category": q["category"],
                "expected": expected,
                "chosen": choice.tool,
                "parse_error": choice.error,
                "ok": choice.tool == expected,
            }
        )
    return rows


def grade_rows(questions: list[dict], answer: AnswerFn) -> list[dict]:
    rows = []
    for q in questions:
        out = answer(q)
        grade = grade_numeric(out["answer"], q["value"], q["unit"])
        context = set(out.get("context_ids", []))
        rows.append(
            {
                "id": q["id"],
                "company": q["company"],
                "category": q["category"],
                "gold": q["answer"],
                "status": grade.status,
                "predicted": grade.predicted.text if grade.predicted else None,
                "any_match": grade.any_match,
                "gold_in_context": bool(context & set(q["gold_chunk_ids"])),
                "prompt_tokens": out.get("prompt_tokens"),
                "answer": out["answer"],
                **{k: out[k] for k in ("tool", "chosen_tool", "query", "fallback") if k in out},
            }
        )
    return rows


def summarize_rows(rows: list[dict]) -> dict:
    def share(subset, status):
        return sum(r["status"] == status for r in subset) / len(subset) if subset else None

    with_gold = [r for r in rows if r["gold_in_context"]]
    without = [r for r in rows if not r["gold_in_context"]]
    return {
        "n": len(rows),
        "correct": share(rows, "correct"),
        "wrong": share(rows, "wrong"),
        "unanswered": share(rows, "unanswered"),
        "any_match": sum(r["any_match"] for r in rows) / len(rows) if rows else None,
        "gold_in_context": len(with_gold) / len(rows) if rows else None,
        "correct_when_gold_in_context": share(with_gold, "correct"),
        "correct_when_gold_missing": share(without, "correct"),
        "n_gold_in_context": len(with_gold),
    }


def run_answers(systems: list[str], split: str, settings: Settings | None = None) -> dict:
    from rag10k.retrieval.hybrid import HybridRetriever

    base = settings or get_settings()
    questions = [q for q in load_questions(split=split) if q["type"] == "numeric"]
    retriever = HybridRetriever(base)
    retriever.rewrite_query = CachedRewriter(retriever, JsonlCache(REWRITE_CACHE))
    cache = JsonlCache(ANSWER_CACHE)

    results = {"split": split, "questions": len(questions), "systems": []}
    for name in systems:
        variant = VARIANTS[BEST if name == AGENT else name]
        ensure_collection(base, variant)
        system = RagSystem(retriever, variant, base, cache)
        if name == AGENT:
            chat = CachedChat(base, JsonlCache(AGENT_CACHE))
            system = AgentSystem(system, chat)
        rows = grade_rows(questions, system)
        summary = summarize_rows(rows)
        entry = {"name": name, "description": variant.description, "summary": summary, "rows": rows}
        if name == AGENT:
            entry["description"] = "Agent : SQL sur les faits XBRL, RAG en repli"
            sql = [r for r in rows if r["tool"] == "sql"]
            summary["answered_by_sql"] = len(sql) / len(rows) if rows else None
            summary["correct_when_sql"] = (
                sum(r["status"] == "correct" for r in sql) / len(sql) if sql else None
            )
            summary["fallbacks"] = sum(r["fallback"] is not None for r in rows)
            choice = tool_choice_rows(load_questions(split=split), system.agent)
            entry["tool_choice"] = {
                "summary": {
                    kind: {
                        "n": len(sub),
                        "accuracy": sum(r["ok"] for r in sub) / len(sub) if sub else None,
                    }
                    for kind, sub in [
                        ("all", choice),
                        ("numeric", [r for r in choice if r["type"] == "numeric"]),
                        ("text", [r for r in choice if r["type"] == "text"]),
                    ]
                },
                "rows": choice,
            }
        results["systems"].append(entry)
        print(
            f"{name:28s} juste {summary['correct']:.2f}  faux {summary['wrong']:.2f}  "
            f"sans réponse {summary['unanswered']:.2f}  (appels LLM : {system.calls})"
        )
    return results


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f} %"


def write_results(results: dict, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        f"# Réponses de bout en bout — {name}",
        "",
        f"Split `{results['split']}` : {results['questions']} questions chiffrées. Llama 3 8B "
        "(Ollama, température 0), 5 chunks de contexte. Juste : le premier montant de la "
        "réponse est la valeur XBRL, à l'arrondi affiché près.",
        "",
        "| Système | Juste | Faux | Sans réponse | Chunk or dans le contexte "
        "| Juste si chunk or présent | Juste si absent |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in results["systems"]:
        m = s["summary"]
        if "tool_choice" in s:  # l'agent répond surtout sans chunks : colonnes sans objet
            m = {**m, "gold_in_context": None, "correct_when_gold_in_context": None}
            m["correct_when_gold_missing"] = None
        lines.append(
            f"| {s['description']} | {_pct(m['correct'])} | {_pct(m['wrong'])} | "
            f"{_pct(m['unanswered'])} | {_pct(m['gold_in_context'])} | "
            f"{_pct(m['correct_when_gold_in_context'])} | {_pct(m['correct_when_gold_missing'])} |"
        )
    lines.append("")
    for s in results["systems"]:
        if "tool_choice" not in s:
            continue
        m, tc = s["summary"], s["tool_choice"]["summary"]
        lines += [
            f"Agent : {_pct(m['answered_by_sql'])} des questions chiffrées répondues par SQL, "
            f"juste dans {_pct(m['correct_when_sql'])} de ces cas ; "
            f"{m['fallbacks']} repli(s) sur le RAG.",
            "",
            "| Choix d'outil | Questions | Bon outil |",
            "|---|---|---|",
            *(
                f"| {label} | {tc[k]['n']} | {_pct(tc[k]['accuracy'])} |"
                for k, label in [
                    ("numeric", "Chiffrées (attendu : sql)"),
                    ("text", "Texte (attendu : rag)"),
                    ("all", "Toutes"),
                ]
            ),
            "",
        ]
    (RESULTS_DIR / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    return path
