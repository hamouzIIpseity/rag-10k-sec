"""API HTTP du RAG : `uv run rag10k api`, puis http://localhost:8000/docs.

Deux routes :
- `GET /health` : le service répond (ne charge aucun modèle) ;
- `POST /ask` : la même réponse que `rag10k ask`, en JSON.

Le pipeline (embeddings, reranker, BM25) est chargé à la première question,
pas au démarrage. Les tests remplacent `ask_rag` et `ask_agent` par des
fonctions factices.
"""

from collections.abc import Callable
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    agent: bool = False  # agent SQL sur les faits XBRL, RAG en repli (toujours local)
    local_only: bool = False  # jamais de modèle cloud


class Source(BaseModel):
    chunk_id: str
    ticker: str | None = None
    section: str | None = None
    type: str | None = None
    score: float | None = None


class Routing(BaseModel):
    model_name: str
    is_cloud: bool
    method: str
    complexity: str | None = None
    reasoning: str | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    routing: Routing
    estimated_cost_usd: float
    tool: str | None = None  # agent : "sql" ou "rag"
    sql: str | None = None


@lru_cache(maxsize=1)
def _pipeline():
    from rag10k.generation.pipeline import RAGPipeline

    return RAGPipeline()


def ask_rag(question: str, local_only: bool) -> dict:
    result = _pipeline().answer(question, force_local=local_only)
    routing = result["routing"]
    return {
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"],
        "routing": routing,
        "estimated_cost_usd": routing["estimated_cost_usd"],
    }


@lru_cache(maxsize=1)
def _agent():
    """Un seul agent (et une seule connexion DuckDB) pour toutes les requêtes."""
    from rag10k.generation.agent import Agent
    from rag10k.generation.llm import ollama_chat

    pipeline = _pipeline()
    return Agent(
        lambda messages: ollama_chat(messages, options={"temperature": 0}),
        lambda q: pipeline.answer(q, force_local=True),
    )


def ask_agent(question: str) -> dict:
    from rag10k.config import get_settings

    res = _agent().answer(question)
    return {
        "question": question,
        "answer": res.answer,
        "sources": res.sources,
        "routing": {
            "model_name": get_settings().ollama_model,
            "is_cloud": False,
            "method": "agent",
        },
        "estimated_cost_usd": 0.0,
        "tool": res.tool,
        "sql": res.query,
    }


def create_app(
    rag: Callable[[str, bool], dict] = ask_rag,
    agent: Callable[[str], dict] = ask_agent,
) -> FastAPI:
    app = FastAPI(title="rag10k", description="Questions sur les rapports 10-K de la SEC.")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> dict:
        return agent(req.question) if req.agent else rag(req.question, req.local_only)

    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port)
