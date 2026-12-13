"""Téléchargement des rapports annuels 10-K depuis SEC EDGAR.

Les 10-K sont en HTML sur EDGAR. On les garde tels quels dans
`data/raw_pdfs/<TICKER>_10K_<date>.htm` (le nom du dossier date d'une
première version qui visait des PDF).

Une entreprise déjà téléchargée est sautée, sauf avec `refresh=True` : le
corpus ne change donc pas d'une exécution à l'autre sans qu'on le demande.

La SEC exige un User-Agent avec un contact (variable `SEC_USER_AGENT`).
Doc : https://www.sec.gov/os/accessing-edgar-data
"""

import time
from pathlib import Path

import requests

from rag10k.config import Settings, get_settings

# CIK (identifiant SEC) des entreprises du corpus.
COMPANIES = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
    "AMZN": "0001018724",
    "TSLA": "0001318605",
    "GOOGL": "0001652044",
    "META": "0001326801",
}


def sec_headers(settings: Settings) -> dict[str, str]:
    return {"User-Agent": settings.require_sec_user_agent()}


def existing_filings(raw_dir: Path, ticker: str) -> list[Path]:
    return sorted(raw_dir.glob(f"{ticker.upper()}_10K_*"))


def latest_10k(cik: str, settings: Settings) -> dict | None:
    """Métadonnées du dernier 10-K déposé pour ce CIK (API `submissions`)."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=sec_headers(settings), timeout=30)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            return {
                "accessionNumber": recent["accessionNumber"][i],
                "primaryDocument": recent["primaryDocument"][i],
                "filingDate": recent["filingDate"][i],
            }
    return None


def find_cik(ticker: str, settings: Settings) -> dict | None:
    """CIK et nom officiel d'un ticker, via le fichier public ticker -> CIK de la SEC."""
    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=sec_headers(settings),
        timeout=30,
    )
    resp.raise_for_status()
    for entry in resp.json().values():
        if entry["ticker"].upper() == ticker.upper():
            return {"cik": str(entry["cik_str"]).zfill(10), "name": entry["title"]}
    return None


def download_filing(
    ticker: str, cik: str, settings: Settings | None = None, refresh: bool = False
) -> Path | None:
    """Télécharge le dernier 10-K d'une entreprise. Retourne le chemin du fichier."""
    settings = settings or get_settings()
    ticker = ticker.upper()
    settings.raw_dir.mkdir(parents=True, exist_ok=True)

    already = existing_filings(settings.raw_dir, ticker)
    if already and not refresh:
        print(f"[{ticker}] déjà présent ({already[-1].name}), rien à télécharger.")
        return already[-1]

    filing = latest_10k(cik, settings)
    if filing is None:
        print(f"[{ticker}] aucun 10-K trouvé.")
        return None

    accession = filing["accessionNumber"].replace("-", "")
    url = (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/"
        f"{filing['primaryDocument']}"
    )
    time.sleep(0.3)  # rythme poli envers l'API de la SEC
    resp = requests.get(url, headers=sec_headers(settings), timeout=60)
    resp.raise_for_status()

    ext = Path(filing["primaryDocument"]).suffix or ".htm"
    out_path = settings.raw_dir / f"{ticker}_10K_{filing['filingDate']}{ext}"
    out_path.write_bytes(resp.content)
    print(f"[{ticker}] téléchargé -> {out_path.name}")
    return out_path


def download_all(settings: Settings | None = None, refresh: bool = False) -> None:
    settings = settings or get_settings()
    for ticker, cik in COMPANIES.items():
        try:
            download_filing(ticker, cik, settings, refresh=refresh)
        except requests.RequestException as error:
            print(f"[{ticker}] erreur : {error}")
