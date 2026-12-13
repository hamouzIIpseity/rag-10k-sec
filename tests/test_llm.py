from types import SimpleNamespace

import httpx
import openai

from rag10k.generation.llm import call_cloud


def _local(system_prompt, user_prompt, settings=None):
    return "réponse locale"


class FakeClient:
    def __init__(self, error=None, content="réponse cloud"):
        def create(**kwargs):
            if error:
                raise error
            message = SimpleNamespace(content=content)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def _status_error(cls, status):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return cls("erreur", response=httpx.Response(status, request=request), body=None)


def test_cloud_answer_when_api_works():
    assert call_cloud("s", "u", client=FakeClient(), local=_local) == ("réponse cloud", True)


def test_quota_error_falls_back_to_local_with_note():
    client = FakeClient(error=_status_error(openai.RateLimitError, 429))
    answer, used_cloud = call_cloud("s", "u", client=client, local=_local)
    assert not used_cloud
    assert answer.startswith(
        "[Note: appel cloud impossible (429), réponse générée en local à la place]"
    )
    assert answer.endswith("réponse locale")


def test_connection_error_falls_back_to_local():
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    client = FakeClient(error=openai.APIConnectionError(request=request))
    answer, used_cloud = call_cloud("s", "u", client=client, local=_local)
    assert not used_cloud
    assert "(APIConnectionError)" in answer and answer.endswith("réponse locale")


def test_missing_key_uses_local_without_calling_openai():
    answer, used_cloud = call_cloud("s", "u", local=_local)
    assert not used_cloud
    assert answer.startswith("[Note: OPENAI_API_KEY absente")


def test_pipeline_reports_local_model_and_zero_cost_after_cloud_fallback(monkeypatch):
    from rag10k.generation import pipeline as p
    from rag10k.routing.router import LOCAL_MODEL_NAME, RoutingDecision

    chunk = {"ticker": "AAPL", "section_title": "Risk", "type": "text", "chunk_id": "c1"}
    retriever = SimpleNamespace(
        search=lambda *a, **k: [{**chunk, "content": "texte"}], last_rewritten_query=None
    )
    complex_route = RoutingDecision("complex", True, "GPT-4o-mini (cloud, payant)", "r", "h")
    monkeypatch.setattr(p, "route_question", lambda q, force_local: complex_route)
    monkeypatch.setattr(p, "call_cloud", lambda *a, **k: ("[Note: ...]\n\nlocal", False))
    routing = p.RAGPipeline(retriever=retriever).answer("q")["routing"]
    assert routing["is_cloud"] is False
    assert routing["model_name"] == LOCAL_MODEL_NAME
    assert routing["estimated_cost_usd"] == 0
