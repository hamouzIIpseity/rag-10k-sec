"""Ablation du retrieval : chaque étage du pipeline réel, mesuré sur le jeu d'éval.

On part de la recherche dense seule et on ajoute les étages un à un (BM25,
fusion RRF, filtre entreprise, reranker, reformulation). Chaque variante
appelle `HybridRetriever.rank`, le code de production, avec certains
étages coupés. Aucune métrique ne passe par un LLM juge : on compare la
liste classée aux chunks or de `eval/questions.jsonl`.

Les reformulations du LLM sont mises en cache (`eval/cache/rewrites.jsonl`).
"""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from rag10k.config import Settings, get_settings
from rag10k.evaluation.cache import JsonlCache, cache_key
from rag10k.evaluation.dataset import EVAL_DIR, load_questions
from rag10k.evaluation.metrics import (
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize,
    value_at_k,
)
from rag10k.evaluation.numbers import value_pattern
from rag10k.retrieval.hybrid import RetrievalConfig

RESULTS_DIR = EVAL_DIR / "results"
REWRITE_CACHE = EVAL_DIR / "cache" / "rewrites.jsonl"
KS = (1, 5, 10)
METRICS = [
    "hit@1",
    "hit@5",
    "hit@10",
    "mrr@10",
    "recall@10",
    "hit@pool",
    "value@1",
    "value@5",
    "value@10",
]

# Préfixes d'embedding. Le code d'origine utilisait ceux de la famille E5
# ("query: " / "passage: ") ; bge-small-en-v1.5 attend une instruction pour
# la question (facultative en v1.5) et rien pour les passages. Chaque
# convention a sa collection Qdrant, réservée à l'évaluation : la collection
# de l'application n'est pas touchée.
E5 = {
    "embedding_query_prefix": "query: ",
    "embedding_passage_prefix": "passage: ",
    "qdrant_collection": "rag10k_eval_e5",
}
NO_PREFIX = {
    "embedding_query_prefix": "",
    "embedding_passage_prefix": "",
    "qdrant_collection": "rag10k_eval_noprefix",
}
BGE = {
    **NO_PREFIX,
    "embedding_query_prefix": "Represent this sentence for searching relevant passages: ",
}
POOL_40 = {"dense_top_k": 40, "bm25_top_k": 40}


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    config: RetrievalConfig
    settings: dict = field(default_factory=dict)  # surcharges de Settings
    rewrite_prompt: str | None = None  # None : le prompt du retriever
    rewrite_parser: Callable[[str, str], str] | None = None  # None : celui du retriever


def _cfg(**off) -> RetrievalConfig:
    return RetrievalConfig(**{name: False for name in off})


ABLATION = [
    Variant("dense", "Dense seul", _cfg(bm25=0, company_filter=0, rerank=0, rewrite=0), E5),
    Variant("bm25", "BM25 seul", _cfg(dense=0, company_filter=0, rerank=0, rewrite=0), E5),
    Variant(
        "hybrid", "Hybride (dense + BM25, RRF)", _cfg(company_filter=0, rerank=0, rewrite=0), E5
    ),
    Variant("hybrid+filter", "+ filtre entreprise", _cfg(rerank=0, rewrite=0), E5),
    Variant("hybrid+filter+rerank", "+ reranker", _cfg(rewrite=0), E5),
    Variant("pipeline", "+ reformulation (pipeline d'origine)", _cfg(), E5),
]

PREFIX_STUDY = [
    Variant(
        "dense+filter/e5",
        "Dense + filtre, préfixes E5 (origine)",
        _cfg(bm25=0, rerank=0, rewrite=0),
        E5,
    ),
    Variant(
        "dense+filter/bge",
        "Dense + filtre, instruction bge",
        _cfg(bm25=0, rerank=0, rewrite=0),
        BGE,
    ),
    Variant(
        "dense+filter/none",
        "Dense + filtre, sans préfixe",
        _cfg(bm25=0, rerank=0, rewrite=0),
        NO_PREFIX,
    ),
    Variant("pipeline/bge", "Pipeline, instruction bge", _cfg(), BGE),
    Variant("pipeline/none", "Pipeline, sans préfixe (corrigé)", _cfg(), NO_PREFIX),
]

POOL_STUDY = [
    Variant(
        "rerank/none/pool40",
        "Sans reformulation, 40+40 candidats, sans préfixe",
        _cfg(rewrite=0),
        {**NO_PREFIX, **POOL_40},
    ),
    Variant(
        "pipeline/none/pool40",
        "Pipeline corrigé, 40+40 candidats",
        _cfg(),
        {**NO_PREFIX, **POOL_40},
    ),
]

VARIANTS = {v.name: v for v in ABLATION + PREFIX_STUDY + POOL_STUDY}
BASELINE = "pipeline"
BEST = "pipeline/none"  # choisi sur dev (voir docs/JOURNAL.md, itération 16)


def ensure_collection(settings: Settings, variant: Variant) -> None:
    """Crée la collection de la variante si elle manque ou n'a pas tous les chunks."""
    from qdrant_client import QdrantClient

    from rag10k.indexing.qdrant_index import index_all
    from rag10k.store import load_chunks

    target = replace(settings, **variant.settings)
    client = QdrantClient(url=target.qdrant_url)
    expected = len(load_chunks(target.chunks_path))
    if client.collection_exists(target.qdrant_collection):
        if client.count(target.qdrant_collection, exact=True).count == expected:
            return
    print(f"Indexation de la collection d'évaluation {target.qdrant_collection}...")
    index_all(target)


class CachedRewriter:
    """Remplace `retriever.rewrite_query` : même appel LLM, mais mis en cache."""

    def __init__(self, retriever, cache: JsonlCache):
        self.retriever = retriever
        self.cache = cache
        self.calls = 0

    def __call__(self, query: str) -> str:
        r = self.retriever
        key = cache_key(r.settings.ollama_model, r.rewrite_prompt, query)
        hit = self.cache.get(key)
        if hit is None:
            self.calls += 1
            hit = self.cache.put(
                key,
                {
                    "model": r.settings.ollama_model,
                    "question": query,
                    "raw": r.llm_rewrite_raw(query),
                },
            )
        return r.parse_rewrite(hit["raw"], query)


def evaluate_question(retriever, question: dict, config: RetrievalConfig) -> dict:
    retriever.last_rewritten_query = None
    ticker = retriever.companies.single_ticker(question["question"])
    ranked = [cid for cid, _ in retriever.rank(question["question"], config, ticker)]
    gold = set(question["gold_chunk_ids"])
    row = {
        "id": question["id"],
        "type": question["type"],
        "company": question["company"],
        "top10": ranked[:10],
        "rewrite": retriever.last_rewritten_query,
        "hit@pool": hit_at_k(ranked, gold, len(ranked)),
        "mrr@10": reciprocal_rank(ranked[:10], gold),
        "recall@10": recall_at_k(ranked, gold, 10),
    }
    for k in KS:
        row[f"hit@{k}"] = hit_at_k(ranked, gold, k)
    if question["type"] == "numeric":
        texts = [retriever.bm25.by_id[cid]["content"] for cid in ranked[:10]]
        pattern = value_pattern(question["evidence"])
        for k in KS:
            row[f"value@{k}"] = value_at_k(texts, pattern, k)
    return row


def run_variants(variants: list[Variant], split: str, settings: Settings | None = None) -> dict:
    from rag10k.retrieval.hybrid import HybridRetriever

    base = settings or get_settings()
    questions = load_questions(split=split)
    retriever = HybridRetriever(base)
    default_prompt, default_parser = retriever.rewrite_prompt, retriever.parse_rewrite
    rewriter = CachedRewriter(retriever, JsonlCache(REWRITE_CACHE))
    retriever.rewrite_query = rewriter
    collections = {}
    for v in variants:
        collections.setdefault(replace(base, **v.settings).qdrant_collection, v)
    for v in collections.values():
        ensure_collection(base, v)

    results = {"split": split, "questions": len(questions), "variants": []}
    for variant in variants:
        retriever.settings = replace(base, **variant.settings)
        retriever.rewrite_prompt = variant.rewrite_prompt or default_prompt
        retriever.parse_rewrite = variant.rewrite_parser or default_parser
        rows = [evaluate_question(retriever, q, variant.config) for q in questions]
        summary = {
            kind: summarize([r for r in rows if kind == "all" or r["type"] == kind], METRICS)
            for kind in ("all", "numeric", "text")
        }
        results["variants"].append(
            {
                "name": variant.name,
                "description": variant.description,
                "config": asdict(variant.config),
                "settings": variant.settings,
                "summary": summary,
                "rows": rows,
            }
        )
        s = summary["all"]
        print(
            f"{variant.name:28s} hit@1 {s['hit@1']:.2f}  hit@5 {s['hit@5']:.2f}  "
            f"hit@10 {s['hit@10']:.2f}  mrr@10 {s['mrr@10']:.2f}"
        )
    retriever.settings = base
    print(f"(appels LLM de reformulation hors cache : {rewriter.calls})")
    return results


def markdown_table(results: dict, kind: str = "all") -> str:
    numeric = kind == "numeric"
    head = "| Variante | hit@1 | hit@5 | hit@10 | MRR@10 | recall@10 | pool |"
    sep = "|---|---|---|---|---|---|---|"
    if numeric:
        head += " valeur@5 |"
        sep += "---|"
    lines = [head, sep]
    for v in results["variants"]:
        s = v["summary"][kind]
        cells = [s["hit@1"], s["hit@5"], s["hit@10"], s["mrr@10"], s["recall@10"], s["hit@pool"]]
        if numeric:
            cells.append(s["value@5"])
        lines.append(f"| {v['description']} | " + " | ".join(f"{c:.2f}" for c in cells) + " |")
    return "\n".join(lines)


def write_results(results: dict, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"{name}.json"
    json_path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = {
        kind: results["variants"][0]["summary"][kind]["n"] for kind in ("all", "numeric", "text")
    }
    md = [
        f"# Retrieval — {name}",
        "",
        f"Split `{results['split']}` : {counts['all']} questions "
        f"({counts['numeric']} chiffrées, {counts['text']} texte). "
        "hit@k : un chunk or dans les k premiers. Le pipeline passe les 5 premiers au LLM. "
        "pool : un chunk or parmi tous les candidats avant coupe. "
        "valeur@5 : le chiffre attendu apparaît dans le texte des 5 premiers.",
        "",
        "## Toutes les questions",
        "",
        markdown_table(results, "all"),
        "",
        "## Questions chiffrées",
        "",
        markdown_table(results, "numeric"),
        "",
        "## Questions texte",
        "",
        markdown_table(results, "text"),
        "",
    ]
    (RESULTS_DIR / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    return json_path
