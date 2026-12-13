from types import SimpleNamespace

from fastapi.testclient import TestClient

from rag10k.api import create_app

ROUTING = {"model_name": "llama3", "is_cloud": False, "method": "heuristic", "complexity": "simple"}


def fake_rag(question: str, local_only: bool) -> dict:
    return {
        "question": question,
        "answer": f"local_only={local_only}",
        "sources": [{"chunk_id": "AAPL-1", "ticker": "AAPL", "section": "Risk", "type": "text"}],
        "routing": ROUTING,
        "estimated_cost_usd": 0.0,
    }


def fake_agent(question: str) -> dict:
    return {
        "question": question,
        "answer": "391 milliards",
        "sources": [],
        "routing": {**ROUTING, "method": "agent"},
        "estimated_cost_usd": 0.0,
        "tool": "sql",
        "sql": "SELECT value FROM facts",
    }


client = TestClient(create_app(rag=fake_rag, agent=fake_agent))


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_rag():
    r = client.post("/ask", json={"question": "Risques d'Apple ?", "local_only": True})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "local_only=True"
    assert body["sources"][0]["ticker"] == "AAPL"
    assert body["routing"]["model_name"] == "llama3"
    assert body["tool"] is None


def test_ask_agent():
    body = client.post("/ask", json={"question": "CA d'Apple en 2024 ?", "agent": True}).json()
    assert body["tool"] == "sql"
    assert body["sql"].startswith("SELECT")


def test_ask_rejects_empty_question():
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_agent_returns_the_pipeline_sources(monkeypatch):
    from rag10k import api
    from rag10k.generation import llm

    source = {"ticker": "AAPL", "section": "Risk", "type": "text", "chunk_id": "AAPL-1"}
    pipeline = SimpleNamespace(
        answer=lambda q, force_local: {"answer": "texte du 10-K", "sources": [source]}
    )
    monkeypatch.setattr(api, "_pipeline", lambda: pipeline)
    monkeypatch.setattr(llm, "ollama_chat", lambda messages, options=None: '{"tool": "rag"}')
    api._agent.cache_clear()
    try:
        body = (
            TestClient(api.create_app())
            .post("/ask", json={"question": "Risques d'Apple ?", "agent": True})
            .json()
        )
        assert api._agent() is api._agent()  # un seul agent réutilisé
    finally:
        api._agent.cache_clear()
    assert body["tool"] == "rag" and body["answer"] == "texte du 10-K"
    assert body["sources"] == [{**source, "score": None}]
