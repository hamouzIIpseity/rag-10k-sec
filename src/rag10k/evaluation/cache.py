"""Cache des appels LLM de l'évaluation (`eval/cache/*.jsonl`, versionné).

Une reformulation ou une réponse est identifiée par le modèle, le prompt et
la question. Relancer l'évaluation réutilise les sorties déjà obtenues : les
chiffres publiés se recalculent à l'identique, sans Ollama.
"""

import hashlib
import json
from pathlib import Path


def cache_key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:24]


class JsonlCache:
    def __init__(self, path: Path):
        self.path = path
        self._data: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self._data[record["key"]] = record

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, key: str, record: dict) -> dict:
        record = {"key": key, **record}
        self._data[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
