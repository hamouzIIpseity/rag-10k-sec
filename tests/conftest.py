import pytest

from rag10k.config import get_settings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Chaque test a son propre dossier data/ et aucune clé OpenAI."""
    monkeypatch.setenv("RAG10K_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("SEC_USER_AGENT", "")
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()
