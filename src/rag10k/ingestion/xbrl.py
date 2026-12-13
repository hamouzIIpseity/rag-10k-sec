"""Faits XBRL de la SEC (API `companyfacts`) : la vérité terrain chiffrée.

Chaque 10-K est déposé avec ses chiffres balisés en XBRL. L'API
`companyfacts` renvoie, pour une entreprise, tous les faits de tous ses
dépôts. On ne garde que ceux du 10-K indexé (date de dépôt lue dans le
`source_file` des chunks), donc exactement les chiffres imprimés dans le
document que le RAG interroge, années de comparaison comprises.

Doc : https://www.sec.gov/edgar/sec-api-documentation
"""

import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests

from rag10k.config import Settings, get_settings
from rag10k.ingestion.download import COMPANIES, sec_headers

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"


@dataclass(frozen=True)
class Fact:
    concept: str
    unit: str  # "USD" ou "USD/shares"
    value: float
    end: date
    start: date | None  # None pour un solde à une date (bilan)
    accn: str
    filed: str

    @property
    def is_annual(self) -> bool:
        return self.start is not None and 350 <= (self.end - self.start).days <= 380


def xbrl_dir(settings: Settings) -> Path:
    return settings.data_dir / "xbrl"


def fetch_companyfacts(
    ticker: str, settings: Settings | None = None, refresh: bool = False
) -> Path:
    """Télécharge `data/xbrl/<TICKER>.json` (sauté s'il existe déjà)."""
    settings = settings or get_settings()
    path = xbrl_dir(settings) / f"{ticker}.json"
    if path.exists() and not refresh:
        return path
    url = COMPANYFACTS_URL.format(cik=COMPANIES[ticker])
    time.sleep(0.3)  # rythme poli envers l'API de la SEC
    resp = requests.get(url, headers=sec_headers(settings), timeout=60)
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    print(f"[{ticker}] faits XBRL -> {path}")
    return path


def filing_facts(companyfacts: dict, filed: str) -> list[Fact]:
    """Faits us-gaap déclarés dans le 10-K déposé à la date `filed` (AAAA-MM-JJ)."""
    facts = []
    for concept, body in companyfacts["facts"].get("us-gaap", {}).items():
        for unit, entries in body["units"].items():
            for x in entries:
                if x.get("form") != "10-K" or x.get("filed") != filed:
                    continue
                facts.append(
                    Fact(
                        concept=concept,
                        unit=unit,
                        value=float(x["val"]),
                        end=date.fromisoformat(x["end"]),
                        start=date.fromisoformat(x["start"]) if "start" in x else None,
                        accn=x["accn"],
                        filed=filed,
                    )
                )
    return facts


def load_filing_facts(ticker: str, filed: str, settings: Settings | None = None) -> list[Fact]:
    settings = settings or get_settings()
    data = json.loads(fetch_companyfacts(ticker, settings).read_text(encoding="utf-8"))
    return filing_facts(data, filed)


FACTS_COLUMNS = (
    "ticker, concept, label, fiscal_year, period_start, period_end, value, unit, form, filed"
)


def facts_db_path(settings: Settings) -> Path:
    return settings.data_dir / "facts.duckdb"


def facts_rows(ticker: str, companyfacts: dict, filed: str) -> list[tuple]:
    """Lignes de la table `facts` pour le 10-K déposé à `filed`.

    On garde les flux annuels et les soldes de bilan, pas les trimestres.
    L'exercice porte le nom de l'année de clôture, comme dans les questions.
    """
    labels = {c: b.get("label") or c for c, b in companyfacts["facts"].get("us-gaap", {}).items()}
    seen, rows = set(), []
    for f in filing_facts(companyfacts, filed):
        if f.start is not None and not f.is_annual:
            continue
        key = (f.concept, f.unit, f.start, f.end)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            (
                ticker,
                f.concept,
                labels[f.concept],
                f.end.year,
                f.start,
                f.end,
                f.value,
                f.unit,
                "10-K",
                filed,
            )
        )
    return rows


def build_facts_db(settings: Settings | None = None) -> Path:
    """Construit `data/facts.duckdb` : une table `facts`, une ligne par chiffre XBRL."""
    import duckdb

    from rag10k.evaluation.dataset import filed_dates

    settings = settings or get_settings()
    rows = []
    for ticker, filed in filed_dates(settings).items():
        data = json.loads(fetch_companyfacts(ticker, settings).read_text(encoding="utf-8"))
        rows += facts_rows(ticker, data, filed)
    path = facts_db_path(settings)
    if not rows:
        raise RuntimeError(f"Aucun fait XBRL trouvé : {path} n'est pas réécrit.")
    path.unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE facts (ticker VARCHAR, concept VARCHAR, label VARCHAR, fiscal_year INTEGER,"
        " period_start DATE, period_end DATE, value DOUBLE, unit VARCHAR, form VARCHAR,"
        " filed VARCHAR)"
    )
    con.executemany(f"INSERT INTO facts ({FACTS_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    con.close()
    print(f"{len(rows)} faits -> {path}")
    return path
