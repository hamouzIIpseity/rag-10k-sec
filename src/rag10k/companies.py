"""Détection des entreprises citées dans une question.

Sert à deux endroits :
- le retrieval filtre sur le ticker quand une seule entreprise est citée, pour
  qu'une question sur NVIDIA ne remonte pas un passage de Microsoft ;
- le routeur heuristique compte les entreprises citées (une comparaison est
  une question complexe).

Les alias de base sont ci-dessous. Les entreprises ajoutées depuis l'interface
sont enregistrées dans `data/company_aliases.json` et fusionnées au chargement.
"""

import json
import re
from pathlib import Path

BASE_ALIASES: dict[str, list[str]] = {
    "AAPL": ["apple", "iphone", "ipad", "macbook", "aapl"],
    "MSFT": ["microsoft", "azure", "msft"],
    "NVDA": ["nvidia", "nvda", "geforce"],
    "AMZN": ["amazon", "aws", "amzn"],
    "TSLA": ["tesla", "tsla", "elon musk"],
    "GOOGL": ["alphabet", "google", "googl"],
    "META": ["meta platforms", "meta", "facebook"],
}


class CompanyAliases:
    """Table ticker -> alias, avec persistance optionnelle sur disque."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.aliases: dict[str, list[str]] = {t: list(a) for t, a in BASE_ALIASES.items()}
        if path is not None and path.exists():
            for ticker, extra in json.loads(path.read_text(encoding="utf-8")).items():
                self._merge(ticker, extra)
        self._compile()

    def _merge(self, ticker: str, aliases: list[str]) -> None:
        ticker = ticker.upper().strip()
        current = self.aliases.setdefault(ticker, [])
        for alias in [*aliases, ticker.lower()]:
            alias = alias.lower().strip()
            if alias and alias not in current:
                current.append(alias)

    def _compile(self) -> None:
        # Mots entiers seulement : "aws" ne doit pas matcher "laws", ni "meta" "metadata".
        self._patterns = {
            ticker: re.compile(
                r"(?<!\w)(?:" + "|".join(re.escape(a) for a in aliases) + r")(?!\w)", re.IGNORECASE
            )
            for ticker, aliases in self.aliases.items()
        }

    def register(self, ticker: str, aliases: list[str]) -> None:
        """Ajoute une entreprise (en mémoire et dans le fichier JSON s'il y en a un)."""
        ticker = ticker.upper().strip()
        self._merge(ticker, aliases)
        self._compile()
        if self.path is None:
            return
        saved = {}
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        saved[ticker] = self.aliases[ticker]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")

    def mentioned(self, text: str) -> set[str]:
        """Tous les tickers cités dans le texte (0, 1 ou plusieurs)."""
        return {ticker for ticker, pattern in self._patterns.items() if pattern.search(text)}

    def single_ticker(self, text: str) -> str | None:
        """Le ticker si UNE seule entreprise est citée, sinon None.

        Avec plusieurs entreprises (comparaison) ou aucune, on ne filtre pas.
        """
        found = self.mentioned(text)
        return found.pop() if len(found) == 1 else None
