"""Appels aux LLM : Llama 3 local via Ollama, ou modèle cloud via l'API OpenAI.

Le chemin cloud retombe toujours sur le modèle local s'il ne peut pas aboutir
(pas de clé, quota épuisé, réseau...). La réponse le signale par une note.
"""

import openai
from ollama import Client

from rag10k.config import Settings, get_settings

Messages = list[dict[str, str]]


def _messages(system_prompt: str, user_prompt: str) -> Messages:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def ollama_chat(
    messages: Messages, options: dict | None = None, settings: Settings | None = None
) -> str:
    settings = settings or get_settings()
    client = Client(host=settings.ollama_host)
    response = client.chat(model=settings.ollama_model, messages=messages, options=options)
    return response["message"]["content"]


def call_local(system_prompt: str, user_prompt: str, settings: Settings | None = None) -> str:
    return ollama_chat(_messages(system_prompt, user_prompt), settings=settings)


def _error_code(error: openai.APIError) -> str:
    status = getattr(error, "status_code", None)
    return str(status or error.code or type(error).__name__)


def call_cloud(
    system_prompt: str,
    user_prompt: str,
    settings: Settings | None = None,
    client: openai.OpenAI | None = None,
    local=call_local,
) -> tuple[str, bool]:
    """Appelle le modèle cloud, ou le modèle local en secours (avec une note).

    Renvoie `(réponse, cloud_utilisé)` : `False` quand le modèle local a répondu.
    """
    settings = settings or get_settings()
    if client is None and not settings.openai_api_key:
        answer = local(system_prompt, user_prompt, settings=settings)
        return (
            f"[Note: OPENAI_API_KEY absente, réponse générée en local à la place]\n\n{answer}",
            False,
        )

    try:
        client = client or openai.OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=settings.openai_model, messages=_messages(system_prompt, user_prompt)
        )
        return response.choices[0].message.content, True
    except openai.APIError as error:
        answer = local(system_prompt, user_prompt, settings=settings)
        return (
            f"[Note: appel cloud impossible ({_error_code(error)}), "
            f"réponse générée en local à la place]\n\n{answer}"
        ), False
