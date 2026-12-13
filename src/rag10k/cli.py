"""Point d'entrée en ligne de commande : `uv run rag10k <commande>`.

Les étapes du pipeline, dans l'ordre :
    download -> parse -> chunk -> index -> ask / app / api

Chaque étape saute le travail déjà fait ; relancer une commande est sans risque.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def _download(args) -> None:
    from rag10k.ingestion.download import download_all

    download_all(refresh=args.refresh)


def _parse(args) -> None:
    from rag10k.ingestion.parse import parse_all

    parse_all(force=args.force)


def _chunk(args) -> None:
    from rag10k.indexing.chunking import chunk_all

    chunk_all(force=args.force, captions=not args.no_captions)


def _index(args) -> None:
    from rag10k.indexing.qdrant_index import index_all

    index_all(recreate=args.recreate)


def _ask(args) -> None:
    if args.agent:
        return _ask_agent(args)
    from rag10k.generation.pipeline import RAGPipeline

    result = RAGPipeline().answer(
        args.question, top_k=args.top_k, force_local=args.local, rewrite=not args.no_rewrite
    )
    routing = result["routing"]
    print(f"\nQUESTION : {result['question']}")
    if result["rewritten_query"]:
        print(f"Reformulation : {result['rewritten_query']}")
    print(f"\nRÉPONSE :\n{result['answer']}")
    print(
        f"\nROUTAGE : {routing['model_name']} ({routing['complexity']}, "
        f"méthode {routing['method']}, coût estimé ${routing['estimated_cost_usd']})"
    )
    print("\nSOURCES :")
    for i, src in enumerate(result["sources"], 1):
        print(
            f"  [{i}] {src['ticker']} | {src['type']} | {src['section'][:60]} | {src['chunk_id']}"
        )


def _ask_agent(args) -> None:
    from rag10k.generation.agent import Agent
    from rag10k.generation.llm import ollama_chat
    from rag10k.generation.pipeline import RAGPipeline

    pipeline = RAGPipeline()
    agent = Agent(
        lambda messages: ollama_chat(messages, options={"temperature": 0}),
        lambda q: pipeline.answer(q, top_k=args.top_k, force_local=True),
    )
    result = agent.answer(args.question)
    print(f"\nQUESTION : {args.question}")
    print(f"OUTIL : {result.tool}" + (f" (repli : {result.fallback})" if result.fallback else ""))
    if result.query:
        print(f"SQL : {result.query}")
    print(f"\nRÉPONSE :\n{result.answer}")


def _facts_db(args) -> None:
    from rag10k.ingestion.xbrl import build_facts_db

    build_facts_db()


def _app(args) -> None:
    from rag10k.config import PROJECT_ROOT

    app_path = Path(__file__).parent / "app" / "streamlit_app.py"
    # Lancé depuis la racine du dépôt : Streamlit y trouve .streamlit/ quel que
    # soit le dossier courant de l'utilisateur.
    command = [sys.executable, "-m", "streamlit", "run", str(app_path), *args.extra]
    sys.exit(subprocess.call(command, cwd=PROJECT_ROOT))


def _api(args) -> None:
    from rag10k.api import serve

    serve(host=args.host, port=args.port)


def _eval_build(args) -> None:
    import json

    from rag10k.evaluation.dataset import QUESTIONS_PATH, build

    report = build()
    summary = {k: v for k, v in report.items() if k != "numeric_dropped"}
    print(json.dumps(summary, indent=1))
    print(
        f"{len(report['numeric_dropped'])} question(s) chiffrée(s) retirée(s) -> {QUESTIONS_PATH}"
    )


def _eval_retrieval(args) -> None:
    from rag10k.evaluation import retrieval_eval as r

    names = args.variants.split(",") if args.variants else list(r.VARIANTS)
    results = r.run_variants([r.VARIANTS[n] for n in names], args.split)
    print(f"-> {r.write_results(results, args.name or f'retrieval_{args.split}')}")


def _eval_answers(args) -> None:
    from rag10k.evaluation import answer_eval as a
    from rag10k.evaluation.retrieval_eval import BASELINE, BEST

    names = args.systems.split(",") if args.systems else [BASELINE, BEST]
    results = a.run_answers(names, args.split)
    print(f"-> {a.write_results(results, args.name or f'answers_{args.split}')}")


def _eval_router(args) -> None:
    from rag10k.evaluation.router_eval import run_router_eval, write_results

    print(f"-> {write_results(run_router_eval())}")


def _eval_gate(args) -> None:
    from rag10k.evaluation.gate import MIN_HIT_AT_5, run_gate

    ok = run_gate(MIN_HIT_AT_5 if args.min_hit5 is None else args.min_hit5)
    sys.exit(0 if ok else 1)


def _eval_ragas(args) -> None:
    from rag10k.evaluation.ragas_eval import main

    main()


def _router_data(args) -> None:
    from rag10k.routing.training import generate_dataset

    generate_dataset()


def _train_router(args) -> None:
    from rag10k.routing.training import train

    train()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag10k", description="RAG hybride sur les rapports 10-K de la SEC."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="télécharge les 10-K depuis SEC EDGAR")
    p.add_argument("--refresh", action="store_true", help="retélécharge le dernier 10-K")
    p.set_defaults(func=_download)

    p = sub.add_parser("parse", help="parse les 10-K HTML avec Unstructured")
    p.add_argument("--force", action="store_true", help="reparse les fichiers déjà parsés")
    p.set_defaults(func=_parse)

    p = sub.add_parser("chunk", help="découpe les documents en chunks")
    p.add_argument("--force", action="store_true", help="rechunke les documents déjà faits")
    p.add_argument(
        "--no-captions",
        action="store_true",
        help="sans résumé LLM des tableaux (rapide, sans Ollama)",
    )
    p.set_defaults(func=_chunk)

    p = sub.add_parser("index", help="calcule les embeddings et remplit Qdrant")
    p.add_argument("--recreate", action="store_true", help="supprime et recrée la collection")
    p.set_defaults(func=_index)

    p = sub.add_parser("ask", help="pose une question au RAG")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=None, help="nombre de chunks de contexte")
    p.add_argument("--local", action="store_true", help="force le modèle local")
    p.add_argument("--no-rewrite", action="store_true", help="sans reformulation de la question")
    p.add_argument("--agent", action="store_true", help="agent : SQL sur les faits XBRL, RAG sinon")
    p.set_defaults(func=_ask)

    p = sub.add_parser("facts-db", help="construit data/facts.duckdb (faits XBRL des 10-K)")
    p.set_defaults(func=_facts_db)

    p = sub.add_parser("app", help="lance l'interface Streamlit")
    p.set_defaults(func=_app)

    p = sub.add_parser("api", help="lance l'API HTTP (FastAPI)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_api)

    p = sub.add_parser("eval", help="jeu d'évaluation, ablation du retrieval, réponses")
    eval_sub = p.add_subparsers(dest="eval_command", required=True)
    e = eval_sub.add_parser("build", help="construit eval/questions.jsonl (faits XBRL de la SEC)")
    e.set_defaults(func=_eval_build)
    for name, func, help_text in [
        ("retrieval", _eval_retrieval, "ablation du retrieval (hit@k, MRR), sans LLM juge"),
        ("answers", _eval_answers, "exactitude des réponses chiffrées de bout en bout"),
    ]:
        e = eval_sub.add_parser(name, help=help_text)
        e.add_argument("--split", choices=["dev", "test", "all"], default="dev")
        e.add_argument("--name", help="nom du fichier de résultats (eval/results/<nom>.json)")
        e.set_defaults(func=func)
    eval_sub.choices["retrieval"].add_argument(
        "--variants", help="variantes séparées par des virgules (défaut : toutes)"
    )
    eval_sub.choices["answers"].add_argument(
        "--systems",
        help="variantes de retrieval à évaluer, ou `agent` (défaut : origine et corrigée)",
    )
    e = eval_sub.add_parser("router", help="routeur sur 40 questions réalistes, sans LLM")
    e.set_defaults(func=_eval_router)
    e = eval_sub.add_parser("gate", help="garde-fou CI : seuil de retrieval, tableaux recalculés")
    e.add_argument("--min-hit5", type=float, help="seuil de hit@5 sur test (défaut 0,70)")
    e.set_defaults(func=_eval_gate)
    e = eval_sub.add_parser("ragas", help="ancienne évaluation Ragas (juge Llama 3, peu fiable)")
    e.set_defaults(func=_eval_ragas)

    p = sub.add_parser("router-data", help="génère des questions d'entraînement du routeur")
    p.set_defaults(func=_router_data)

    p = sub.add_parser("train-router", help="entraîne le classifieur du routeur")
    p.set_defaults(func=_train_router)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    # Les options inconnues de `rag10k app` (ex. --server.headless true) vont à Streamlit.
    args, extra = parser.parse_known_args(argv)
    if extra and args.command != "app":
        parser.error(f"arguments inconnus : {' '.join(extra)}")
    args.extra = extra
    args.func(args)


if __name__ == "__main__":
    main()
