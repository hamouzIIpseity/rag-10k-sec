"""Parsing des 10-K HTML avec Unstructured.

Chaque fichier de `data/raw_pdfs/` devient `data/parsed/<nom>.json` : une liste
d'éléments typés (titre, texte, tableau...) avec le ticker et le fichier source
en métadonnées. Un fichier déjà parsé est sauté, sauf avec `force=True`.
"""

import json
import os
from pathlib import Path

from rag10k.config import Settings, get_settings

os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")  # bannière publicitaire d'Unstructured


def elements_to_dicts(elements: list, ticker: str, source_file: str) -> list[dict]:
    """Éléments Unstructured -> dicts JSON, avec ticker et fichier source."""
    from unstructured.staging.base import elements_to_dicts as to_dicts

    parsed = to_dicts(elements)
    for el in parsed:
        el["metadata"]["source_ticker"] = ticker
        el["metadata"]["source_file"] = source_file
    return parsed


def parse_filing(filepath: Path) -> list[dict]:
    from unstructured.partition.html import partition_html

    elements = partition_html(filename=str(filepath), skip_headers_and_footers=True)
    ticker = filepath.stem.split("_")[0]
    return elements_to_dicts(elements, ticker, filepath.name)


def parse_all(settings: Settings | None = None, force: bool = False) -> None:
    settings = settings or get_settings()
    html_files = sorted(settings.raw_dir.glob("*.htm*"))
    if not html_files:
        print(f"Aucun fichier dans {settings.raw_dir}. Lance d'abord `rag10k download`.")
        return

    settings.parsed_dir.mkdir(parents=True, exist_ok=True)
    for filepath in html_files:
        out_path = settings.parsed_dir / f"{filepath.stem}.json"
        if out_path.exists() and not force:
            print(f"{filepath.name} : déjà parsé, sauté.")
            continue

        print(f"Parsing de {filepath.name}...")
        elements = parse_filing(filepath)
        n_tables = sum(1 for e in elements if e["type"] == "Table")
        n_titles = sum(1 for e in elements if e["type"] == "Title")
        print(f"  -> {len(elements)} éléments ({n_titles} titres, {n_tables} tableaux)")
        out_path.write_text(json.dumps(elements, indent=2), encoding="utf-8")
