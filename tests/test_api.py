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
