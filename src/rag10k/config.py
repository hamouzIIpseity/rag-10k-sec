"""Tous les réglages du projet, en un seul endroit.

Chaque valeur peut être changée par une variable d'environnement ou par le
fichier `.env` à la racine du dépôt (voir `.env.example`). Les variables déjà
définies dans l'environnement gagnent sur le fichier `.env`.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # --- Fichiers ---
    data_dir: Path

    # --- SEC EDGAR ---
    sec_user_agent: str

    # --- Qdrant ---
    qdrant_url: str
    qdrant_collection: str

    # --- Modèles ---
    embedding_model: str
    embedding_dim: int
    embedding_query_prefix: str
    embedding_passage_prefix: str
    reranker_model: str
    ollama_host: str
    ollama_model: str
    openai_api_key: str
    openai_model: str

    # --- Retrieval ---
    dense_top_k: int
    bm25_top_k: int
    rrf_k: int
    top_k: int

    # --- Chunking ---
    max_chunk_chars: int
    chunk_overlap: int

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw_pdfs"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks" / "all_chunks.jsonl"

    @property
    def aliases_path(self) -> Path:
        return self.data_dir / "company_aliases.json"

    @property
    def router_dataset_path(self) -> Path:
        return self.data_dir / "routing" / "questions_dataset.csv"

    @property
    def router_model_path(self) -> Path:
        return self.data_dir / "routing" / "router_classifier.joblib"

    def require_sec_user_agent(self) -> str:
        """La SEC refuse les requêtes sans User-Agent identifiable (nom + email)."""
        if not self.sec_user_agent:
            raise RuntimeError(
                "SEC_USER_AGENT manquant. La SEC exige un User-Agent avec un contact, "
                'par exemple SEC_USER_AGENT="Prenom Nom prenom.nom@example.com". '
                "Ajoute-le dans le fichier .env (voir .env.example)."
            )
        return self.sec_user_agent


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        data_dir=Path(_env("RAG10K_DATA_DIR", str(PROJECT_ROOT / "data"))),
        sec_user_agent=_env("SEC_USER_AGENT", ""),
        qdrant_url=_env("QDRANT_URL", "http://localhost:6333"),
        qdrant_collection=_env("QDRANT_COLLECTION", "sec_filings"),
        embedding_model=_env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        embedding_dim=_env_int("EMBEDDING_DIM", 384),
        # bge-small n'utilise pas les préfixes "query: "/"passage: " des modèles E5
        # (docs/JOURNAL.md, itération 16). Vides par défaut.
        embedding_query_prefix=os.environ.get("EMBEDDING_QUERY_PREFIX", ""),
        embedding_passage_prefix=os.environ.get("EMBEDDING_PASSAGE_PREFIX", ""),
        reranker_model=_env("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        ollama_host=_env("OLLAMA_HOST", "http://localhost:11434"),
        ollama_model=_env("OLLAMA_MODEL", "llama3"),
        openai_api_key=_env("OPENAI_API_KEY", ""),
        openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
        dense_top_k=_env_int("DENSE_TOP_K", 20),
        bm25_top_k=_env_int("BM25_TOP_K", 20),
        rrf_k=_env_int("RRF_K", 60),
        top_k=_env_int("TOP_K", 5),
        max_chunk_chars=_env_int("MAX_CHUNK_CHARS", 1000),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
