"""Découpage des éléments parsés en chunks prêts à être indexés.

Stratégie (par structure, pas par taille fixe) :
- un titre, ou une ligne "Item 7." typique des 10-K, ouvre une nouvelle section ;
- le texte d'une section est accumulé puis découpé (~1000 caractères), avec le
  titre de section en préfixe de chaque morceau ;
- chaque tableau devient un chunk entier, jamais coupé : un tableau financier
  coupé en deux devient inutilisable ;
- chaque tableau reçoit un résumé sans chiffres écrit par le LLM local, pour
  qu'il s'embedde mieux (voir docs/JOURNAL.md, itération 10).
"""

import json
import re
from collections.abc import Callable
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag10k.config import Settings, get_settings
from rag10k.generation.llm import ollama_chat
from rag10k.store import load_chunks, replace_document

CAPTION_PROMPT = """Décris en UNE phrase les catégories/postes financiers \
présents dans ce tableau, en utilisant EXACTEMENT les mêmes termes que le \
tableau (ex: si le tableau dit "revenue", écris "revenue", pas "net sales").

RÈGLE ABSOLUE : ne mentionne AUCUN chiffre, AUCUN montant, AUCUNE valeur, \
AUCUNE année — seulement les noms des postes/catégories. Les valeurs exactes \
sont déjà présentes dans le tableau brut juste après ton résumé ; les \
répéter ne sert à rien, et en inventer serait dangereux.

Exemple de tableau :
Revenue — 2024: 60,922, 2023: 26,974
Gross profit — 2024: 44,301, 2023: 15,356

Exemple de résumé correct (sans aucun chiffre) :
Ce tableau présente le revenue et le gross profit sur plusieurs exercices fiscaux.

Section du document : {section}
Tableau :
{table}

Résumé (SANS AUCUN CHIFFRE) :"""

# Les 10-K suivent la convention "Item 1.", "Item 7A.", etc. Unstructured ne
# détecte presque aucun vrai titre dans ce HTML, d'où ce repérage en complément.
ITEM_PATTERN = re.compile(r"^(item\s+\d+[a-z]?\.)", re.IGNORECASE)
YEAR_PATTERN = re.compile(r"^(19|20)\d{2}$")
NUMBER_PATTERN = re.compile(r"^\(?-?[\d.]+\)?$")

Captioner = Callable[[str, str], str]


def clean_caption(caption: str) -> str:
    """Rejette un résumé qui contient un chiffre.

    Un LLM 8B peut inventer des valeurs. Un chiffre faux dans la base est pire
    qu'un tableau sans résumé, donc au moindre chiffre on jette tout le résumé.
    """
    caption = caption.strip().strip('"')
    return "" if re.search(r"\d", caption) else caption


def llm_table_caption(section_title: str, table_text: str) -> str:
    """Résumé du tableau par le LLM local, ou "" si le LLM échoue ou triche."""
    prompt = CAPTION_PROMPT.format(section=section_title, table=table_text[:1500])
    try:
        return clean_caption(ollama_chat([{"role": "user", "content": prompt}]))
    except Exception:
        return ""


def no_caption(section_title: str, table_text: str) -> str:
    return ""


def is_probable_section_header(text: str) -> bool:
    return bool(ITEM_PATTERN.match(text.strip())) and len(text) < 150


def _extract_years(cells: list[str]) -> list[str]:
    return [c for c in cells if YEAR_PATTERN.fullmatch(c.strip())]


def _extract_values(cells: list[str]) -> list[str]:
    """Valeurs numériques d'une ligne, sans les taux de variation.

    Un nombre suivi de "%" est un taux, pas une valeur : sans ce filtre, la ligne
    "Total net sales | $ | 416,161 | 6 | % | $ | 391,035" s'aligne mal sur les années.
    """
    values = []
    for i, tok in enumerate(cells):
        clean = tok.replace(",", "").replace("$", "").strip()
        if not NUMBER_PATTERN.fullmatch(clean):
            continue
        next_tok = cells[i + 1] if i + 1 < len(cells) else None
        if next_tok == "%":
            continue
        values.append(tok)
    return values


def html_table_to_text(html: str) -> str:
    """Tableau HTML -> texte, en accolant chaque valeur à son année.

    Pour un tableau financier classique (en-tête d'années, puis une ligne par
    poste), on produit "Total net sales — 2025: 416,161, 2024: 391,035". Le mot
    "2024" se retrouve à côté du bon chiffre, ce qui aide BM25 et le LLM.
    Sinon, rendu brut ligne par ligne.
    """
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        cells = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(cells)
    if not rows:
        return ""

    # En-tête : première ligne avec au moins 2 années.
    header_years: list[str] = []
    header_idx = -1
    for i, row in enumerate(rows):
        years = _extract_years(row)
        if len(years) >= 2:
            header_years, header_idx = years, i
            break

    lines = []
    for i, row in enumerate(rows):
        if i == header_idx:
            continue
        values = _extract_values(row[1:]) if header_years else []
        if header_years and len(values) == len(header_years):
            pairs = ", ".join(f"{y}: {v}" for y, v in zip(header_years, values, strict=True))
            lines.append(f"{row[0]} — {pairs}")
        else:
            lines.append(" | ".join(row))
    return "\n".join(lines)


def build_chunks_from_document(
    elements: list[dict],
    caption_table: Captioner = llm_table_caption,
    settings: Settings | None = None,
) -> list[dict]:
    settings = settings or get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.max_chunk_chars,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    metadata = elements[0]["metadata"] if elements else {}
    ticker = metadata.get("source_ticker", "UNKNOWN")
    source_file = metadata.get("source_file", "unknown")
    # L'identifiant part du fichier source : deux documents du même ticker
    # (ex. un fichier ajouté depuis l'interface) ne peuvent pas se marcher dessus.
    doc_id = Path(source_file).stem
    n_tables = sum(1 for e in elements if e["type"] == "Table")

    chunks: list[dict] = []
    current_title = "Untitled section"
    buffer: list[str] = []

    def flush_text() -> None:
        full_text = " ".join(buffer).strip()
        buffer.clear()
        if not full_text:
            return
        for piece in splitter.split_text(full_text):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_text_{len(chunks)}",
                    "ticker": ticker,
                    "source_file": source_file,
                    "section_title": current_title,
                    "type": "text",
                    "content": f"[Section: {current_title}]\n{piece}",
                }
            )

    tables_done = 0
    for el in elements:
        text = el.get("text", "").strip()
        if not text:
            continue

        if el["type"] == "Title" or is_probable_section_header(text):
            flush_text()
            current_title = text

        elif el["type"] == "Table":
            flush_text()
            raw_html = el["metadata"].get("text_as_html")
            table_text = html_table_to_text(raw_html) if raw_html else text
            tables_done += 1
            print(f"  [{tables_done}/{n_tables}] tableau {ticker} / {current_title[:40]}")
            caption = caption_table(current_title, table_text)

            content = f"[Section: {current_title}] [Tableau]"
            if caption:
                content += f"\nRésumé : {caption}"
            content += f"\n{table_text}"
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_table_{len(chunks)}",
                    "ticker": ticker,
                    "source_file": source_file,
                    "section_title": current_title,
                    "type": "table",
                    "content": content,
                    "caption": caption,
                }
            )

        else:  # NarrativeText, ListItem, etc.
            buffer.append(text)

    flush_text()
    return chunks


def chunk_all(settings: Settings | None = None, force: bool = False, captions: bool = True) -> None:
    """Chunke chaque document parsé et l'ajoute à `all_chunks.jsonl`.

    Un document dont les chunks sont déjà dans le fichier est sauté, sauf avec
    `force=True` (ses chunks sont alors remplacés).
    """
    settings = settings or get_settings()
    json_files = sorted(settings.parsed_dir.glob("*.json"))
    if not json_files:
        print(f"Aucun fichier dans {settings.parsed_dir}. Lance d'abord `rag10k parse`.")
        return

    existing = load_chunks(settings.chunks_path) if settings.chunks_path.exists() else []
    done_sources = {c["source_file"] for c in existing}
    caption_table = llm_table_caption if captions else no_caption

    for filepath in json_files:
        elements = json.loads(filepath.read_text(encoding="utf-8"))
        source = elements[0]["metadata"].get("source_file") if elements else None
        if source in done_sources and not force:
            print(f"{filepath.stem} : déjà chunké, sauté.")
            continue

        print(f"{filepath.stem} : chunking...")
        doc_chunks = build_chunks_from_document(elements, caption_table, settings)
        replace_document(settings.chunks_path, source, doc_chunks)

        n_tables = sum(1 for c in doc_chunks if c["type"] == "table")
        n_rejected = sum(1 for c in doc_chunks if c["type"] == "table" and not c["caption"])
        print(f"  -> {len(doc_chunks)} chunks ({n_tables} tableaux, {n_rejected} sans résumé)")

    total = len(load_chunks(settings.chunks_path))
    print(f"\nTotal : {total} chunks dans {settings.chunks_path}")
