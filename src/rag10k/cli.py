"""Point d'entrée en ligne de commande : `uv run rag10k <commande>`.

Les étapes du pipeline, dans l'ordre :
    download -> parse -> chunk -> index -> ask / app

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


def _app(args) -> None:
    from rag10k.config import PROJECT_ROOT

    app_path = Path(__file__).parent / "app" / "streamlit_app.py"
    # Lancé depuis la racine du dépôt : Streamlit y trouve .streamlit/ quel que
    # soit le dossier courant de l'utilisateur.
    command = [sys.executable, "-m", "streamlit", "run", str(app_path), *args.extra]
    sys.exit(subprocess.call(command, cwd=PROJECT_ROOT))


def _eval(args) -> None:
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
    p.set_defaults(func=_ask)

    p = sub.add_parser("app", help="lance l'interface Streamlit")
    p.set_defaults(func=_app)

    p = sub.add_parser("eval", help="évaluation Ragas sur un petit jeu de questions")
    p.set_defaults(func=_eval)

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
