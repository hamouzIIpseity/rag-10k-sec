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
    assert call_cloud("s", "u", client=FakeClient(), local=_local) == "réponse cloud"


def test_quota_error_falls_back_to_local_with_note():
    client = FakeClient(error=_status_error(openai.RateLimitError, 429))
    answer = call_cloud("s", "u", client=client, local=_local)
    assert answer.startswith(
        "[Note: appel cloud impossible (429), réponse générée en local à la place]"
    )
    assert answer.endswith("réponse locale")


def test_connection_error_falls_back_to_local():
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    client = FakeClient(error=openai.APIConnectionError(request=request))
    answer = call_cloud("s", "u", client=client, local=_local)
    assert "(APIConnectionError)" in answer and answer.endswith("réponse locale")


def test_missing_key_uses_local_without_calling_openai():
    answer = call_cloud("s", "u", local=_local)
    assert answer.startswith("[Note: OPENAI_API_KEY absente")
