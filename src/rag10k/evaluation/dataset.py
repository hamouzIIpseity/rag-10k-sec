"""Construction du jeu d'évaluation `eval/questions.jsonl`.

Deux sortes de questions :

- **chiffrées** : générées à partir des faits XBRL du 10-K indexé (la SEC
  les publie, balisés par l'entreprise elle-même). La réponse attendue est
  donc vérifiée à la source. Les chunks "or" sont ceux qui contiennent la
  valeur au format du 10-K ("416,161") avec, à côté, un libellé du poste
  ("net sales", "revenue"...). Une question dont la valeur n'est dans aucun
  chunk est retirée : le RAG ne peut pas y répondre, et elle mesurerait le
  chunking, pas le retrieval.
- **texte** : écrites à la main dans `eval/text_questions.jsonl` (segments,
  risques, activité), avec leurs chunks or relus un par un. La construction
  vérifie que ces chunks existent et contiennent les passages cités.

Le découpage dev/test est fixe (graine), stratifié par entreprise et par
type. On règle le pipeline sur dev, on publie les chiffres de test.

Le format est pensé pour les phases suivantes : chaque question chiffrée
garde son concept XBRL, sa période et son numéro de dépôt, pour qu'un
agent SQL sur les mêmes faits puisse être noté avec les mêmes questions.
"""

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from rag10k.config import PROJECT_ROOT, Settings, get_settings
from rag10k.evaluation.numbers import format_10k, value_pattern
from rag10k.ingestion.xbrl import Fact, load_filing_facts
from rag10k.store import load_chunks

EVAL_DIR = PROJECT_ROOT / "eval"
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
TEXT_QUESTIONS_PATH = EVAL_DIR / "text_questions.jsonl"
BUILD_REPORT_PATH = EVAL_DIR / "build_report.json"

SEED = 20261213
QUESTIONS_PER_COMPANY = 10  # questions chiffrées tirées par entreprise (hors paraphrases)
YEAR_WEIGHTS = (0.6, 0.3, 0.1)  # exercice du 10-K, N-1, N-2

COMPANY_NAMES = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon",
    "TSLA": "Tesla",
    "GOOGL": "Alphabet",
    "META": "Meta",
}


@dataclass(frozen=True)
class Category:
    concepts: tuple[str, ...]  # noms XBRL possibles, dans l'ordre de préférence
    instant: bool  # solde de bilan (à une date) plutôt que flux sur l'exercice
    labels: tuple[str, ...]  # libellés attendus près de la valeur dans le 10-K
    templates: tuple[str, ...]  # {company}, {label}, {period}


CATEGORIES: dict[str, Category] = {
    "revenue": Category(
        ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"),
        False,
        ("net sales", "revenue"),
        (
            "What was {company}'s {label} {period}?",
            "How much {label} did {company} report {period}?",
            "What did {company} report as {label} {period}?",
        ),
    ),
    "net_income": Category(
        ("NetIncomeLoss",),
        False,
        ("net income",),
        (
            "What was {company}'s net income {period}?",
            "How much net income did {company} earn {period}?",
            "How much profit did {company} make {period}?",
        ),
    ),
    "operating_income": Category(
        ("OperatingIncomeLoss",),
        False,
        ("operating income", "income from operations"),
        (
            "What was {company}'s operating income {period}?",
            "How much income from operations did {company} report {period}?",
        ),
    ),
    "rnd": Category(
        ("ResearchAndDevelopmentExpense",),
        False,
        ("research and development",),
        (
            "How much did {company} spend on research and development {period}?",
            "What were {company}'s R&D expenses {period}?",
        ),
    ),
    "eps_diluted": Category(
        ("EarningsPerShareDiluted",),
        False,
        ("diluted",),
        (
            "What were {company}'s diluted earnings per share {period}?",
            "What was {company}'s diluted EPS {period}?",
        ),
    ),
    "cash": Category(
        ("CashAndCashEquivalentsAtCarryingValue",),
        True,
        ("cash and cash equivalents",),
        (
            "How much cash and cash equivalents did {company} hold {period}?",
            "What was {company}'s cash and cash equivalents balance {period}?",
        ),
    ),
    "total_assets": Category(
        ("Assets",),
        True,
        ("total assets",),
        (
            "What were {company}'s total assets {period}?",
            "What was the value of {company}'s total assets {period}?",
        ),
    ),
    "total_liabilities": Category(
        ("Liabilities",),
        True,
        ("total liabilities",),
        ("What were {company}'s total liabilities {period}?",),
    ),
    "operating_cash_flow": Category(
        ("NetCashProvidedByUsedInOperatingActivities",),
        False,
        ("operating activities",),
        (
            "How much cash did {company} generate from operating activities {period}?",
            "What was {company}'s net cash provided by operating activities {period}?",
        ),
    ),
    "capex": Category(
        ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
        False,
        ("property and equipment", "property, plant", "productive assets", "capital expenditure"),
        (
            "How much did {company} spend on purchases of property and equipment {period}?",
            "What were {company}'s capital expenditures {period}?",
        ),
    ),
    "cost_of_revenue": Category(
        ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
        False,
        ("cost of",),
        ("What was {company}'s total cost of revenue {period}?",),
    ),
    "income_tax": Category(
        ("IncomeTaxExpenseBenefit",),
        False,
        ("income tax", "provision for"),
        (
            "What was {company}'s provision for income taxes {period}?",
            "How much income tax expense did {company} record {period}?",
        ),
    ),
    "gross_profit": Category(
        ("GrossProfit",),
        False,
        ("gross margin", "gross profit"),
        (
            "What was {company}'s gross margin in dollars {period}?",
            "What was {company}'s gross profit {period}?",
        ),
    ),
    "buybacks": Category(
        ("PaymentsForRepurchaseOfCommonStock",),
        False,
        ("repurchase",),
        ("How much did {company} spend repurchasing its common stock {period}?",),
    ),
}

# Le libellé du chiffre d'affaires dans chaque 10-K, et un synonyme courant.
# Chaque entreprise a une question avec son mot et une avec l'autre : le
# journal (itérations 8 et 11) montre que "net sales"/"revenue" change tout.
REVENUE_WORDING = {
    "AAPL": ("total net sales", "revenue"),
    "AMZN": ("total net sales", "revenue"),
    "MSFT": ("total revenue", "net sales"),
    "NVDA": ("revenue", "net sales"),
    "GOOGL": ("total revenues", "net sales"),
    "META": ("revenue", "net sales"),
    "TSLA": ("total revenues", "net sales"),
}


def _long_date(d: date) -> str:
    return f"{d:%B} {d.day}, {d.year}"


def period_phrase(fact: Fact, ticker: str, rng: random.Random) -> str:
    """Formulations variées de la période. L'exercice porte le nom de l'année
    de clôture (NVIDIA : exercice 2026 clos le 25 janvier 2026). "in 2025" seul
    serait ambigu pour NVIDIA, on ne l'utilise pas pour elle."""
    fy = fact.end.year
    if fact.start is None:
        options = [f"as of {_long_date(fact.end)}", f"at the end of fiscal {fy}"]
    else:
        options = [
            f"in fiscal {fy}",
            f"for fiscal year {fy}",
            f"for the fiscal year ended {_long_date(fact.end)}",
        ]
        if ticker != "NVDA":
            options.append(f"in {fy}")
    return rng.choice(options)


def _filing_from_name(name: str) -> tuple[str, str] | None:
    """`AAPL_10K_2025-10-31.htm` -> ("AAPL", "2025-10-31")."""
    parts = Path(name).stem.split("_")
    if len(parts) != 3 or parts[1] != "10K":
        return None
    return parts[0], parts[2]


def filed_dates(settings: Settings) -> dict[str, str]:
    """Ticker -> date de dépôt du 10-K indexé.

    Lue dans le `source_file` des chunks versionnés (le document réellement
    indexé), sinon dans les noms de fichiers de `data/raw_pdfs`. Lève une
    erreur si aucune n'est trouvée : les commandes qui en dépendent
    écraseraient sinon les données versionnées avec un résultat vide.
    """
    names = []
    if settings.chunks_path.exists():
        names = sorted({c["source_file"] for c in load_chunks(settings.chunks_path)})
    if not names:
        names = sorted(p.name for p in settings.raw_dir.glob("*_10K_*"))
    out = {}
    for name in names:
        parsed = _filing_from_name(name)
        if parsed and parsed[1] > out.get(parsed[0], ""):
            out[parsed[0]] = parsed[1]
    if not out:
        raise FileNotFoundError(
            f"Aucun 10-K trouvé (ni dans {settings.chunks_path}, ni dans {settings.raw_dir}) : "
            "rien n'est réécrit."
        )
    return out


def pick_fact(facts: list[Fact], category: Category, year_index: int) -> Fact | None:
    """Le fait de la catégorie pour l'exercice N - year_index (N = exercice du 10-K)."""
    for concept in category.concepts:
        found = [
            f
            for f in facts
            if f.concept == concept
            and f.unit in ("USD", "USD/shares")
            and f.value > 0  # une perte ou un crédit d'impôt s'écrit entre parenthèses
            and (f.start is None or f.is_annual)
        ]
        if not found:
            continue
        ends = sorted({f.end for f in found}, reverse=True)
        if category.instant:
            # Le bilan donne deux dates ; le tableau des capitaux propres en ajoute
            # d'autres (soldes d'ouverture) qu'on ne veut pas.
            ends = ends[:2]
        if year_index >= len(ends):
            return None
        return next(f for f in found if f.end == ends[year_index])
    return None


def locate_value(
    chunks: list[dict], formatted: str, labels: tuple[str, ...], window: int = 160
) -> tuple[list[str], list[str], str | None]:
    """Chunks qui contiennent la valeur : (avec libellé à côté, sans, extrait)."""
    pattern = value_pattern(formatted)
    labelled, other, excerpt = [], [], None
    for chunk in chunks:
        text = chunk["content"]
        found = False
        for m in pattern.finditer(text):
            if chunk["type"] == "table":
                start = text.rfind("\n", 0, m.start()) + 1
                end = text.find("\n", m.end())
                around = text[start : end if end != -1 else len(text)]
            else:
                around = text[max(0, m.start() - window) : m.end() + window]
            if any(label in around.lower() for label in labels):
                found = True
                excerpt = excerpt or around.strip()[:300]
                break
        if found:
            labelled.append(chunk["chunk_id"])
        elif pattern.search(text):
            other.append(chunk["chunk_id"])
    return labelled, other, excerpt


def numeric_questions(
    chunks: list[dict], settings: Settings, rng: random.Random
) -> tuple[list[dict], list[dict]]:
    """Questions chiffrées gardées, et celles retirées (avec la raison)."""
    by_ticker = defaultdict(list)
    for chunk in chunks:
        by_ticker[chunk["ticker"]].append(chunk)

    kept, dropped = [], []
    for ticker, filed in filed_dates(settings).items():
        facts = load_filing_facts(ticker, filed, settings)
        available = [
            name for name, cat in CATEGORIES.items() if pick_fact(facts, cat, 0) is not None
        ]
        others = [c for c in available if c not in ("revenue", "net_income")]
        chosen = ["revenue", "net_income"] + rng.sample(
            others, min(QUESTIONS_PER_COMPANY - 2, len(others))
        )
        for name in chosen:
            category = CATEGORIES[name]
            year_index = rng.choices(range(3), weights=YEAR_WEIGHTS)[0]
            fact = pick_fact(facts, category, year_index) or pick_fact(facts, category, 0)
            formatted = format_10k(fact.value, fact.unit)
            labelled, other, excerpt = locate_value(by_ticker[ticker], formatted, category.labels)
            group = f"{ticker}-{name}-{fact.end.year}"
            wordings = [None]
            if name == "revenue":
                wordings = list(REVENUE_WORDING[ticker])
            for i, wording in enumerate(wordings):
                template = rng.choice(category.templates)
                question = template.format(
                    company=COMPANY_NAMES[ticker],
                    label=wording or "",
                    period=period_phrase(fact, ticker, rng),
                )
                item = {
                    "id": group + ("" if wording is None else "-" + "ab"[i]),
                    "group": group,
                    "question": question,
                    "company": ticker,
                    "type": "numeric",
                    "category": name,
                    "wording": None if wording is None else ("own" if i == 0 else "synonym"),
                    "answer": _gold_text(fact, formatted),
                    "value": fact.value,
                    "unit": fact.unit,
                    "evidence": formatted,
                    "period": {
                        "fiscal_year": fact.end.year,
                        "start": fact.start.isoformat() if fact.start else None,
                        "end": fact.end.isoformat(),
                    },
                    "xbrl": {"concept": fact.concept, "accn": fact.accn, "filed": fact.filed},
                    "gold_chunk_ids": labelled,
                    "value_only_chunk_ids": other,
                    "verification": (
                        f"XBRL companyfacts us-gaap:{fact.concept} = {fact.value:g} {fact.unit} "
                        f"(10-K accn {fact.accn}). Value '{formatted}' found next to a "
                        f"'{'/'.join(category.labels)}' label in {len(labelled)} chunk(s)"
                        + (f", without label in {len(other)} more" if other else "")
                        + (f'. Excerpt: "{excerpt}"' if excerpt else "")
                    ),
                }
                if labelled:
                    kept.append(item)
                else:
                    dropped.append(
                        {
                            "id": item["id"],
                            "reason": "value not found next to a label in any chunk"
                            if not other
                            else "value only found without a label",
                            "evidence": formatted,
                            "value_only_chunk_ids": other,
                        }
                    )
    return kept, dropped


def _gold_text(fact: Fact, formatted: str) -> str:
    when = f"{'as of' if fact.start is None else 'fiscal year ended'} {_long_date(fact.end)}"
    if fact.unit == "USD/shares":
        return f"${formatted} per diluted share ({when})"
    return f"${formatted} million ({when})"


def text_questions(chunks: list[dict], path: Path = TEXT_QUESTIONS_PATH) -> list[dict]:
    """Questions texte écrites à la main ; échoue si un chunk or a changé."""
    by_id = {c["chunk_id"]: c for c in chunks}
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        for cid in item["gold_chunk_ids"]:
            if cid not in by_id:
                raise ValueError(f"{item['id']} : chunk or introuvable {cid!r}")
        for phrase in item["evidence"]:
            if not any(
                phrase.lower() in by_id[cid]["content"].lower() for cid in item["gold_chunk_ids"]
            ):
                raise ValueError(f"{item['id']} : passage {phrase!r} absent des chunks or")
        items.append({"type": "text", "group": item["id"], **item})
    return items


def assign_splits(items: list[dict], seed: int = SEED, dev_share: float = 0.5) -> None:
    """dev/test par groupe (une paraphrase suit sa question), stratifié par
    entreprise et type : dans chaque strate, mélange fixe puis alternance."""
    strata = defaultdict(list)
    for item in items:
        key = (item["company"], item["type"])
        if item["group"] not in strata[key]:
            strata[key].append(item["group"])
    split_of = {}
    for key in sorted(strata):
        groups = sorted(strata[key])
        random.Random(f"{seed}-{key[0]}-{key[1]}").shuffle(groups)
        n_dev = round(len(groups) * dev_share)
        for i, group in enumerate(groups):
            split_of[group] = "dev" if i < n_dev else "test"
    for item in items:
        item["split"] = split_of[item["group"]]


def load_questions(path: Path = QUESTIONS_PATH, split: str | None = None) -> list[dict]:
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if split and split != "all":
        items = [q for q in items if q["split"] == split]
    return items


def build(settings: Settings | None = None) -> dict:
    """Construit `eval/questions.jsonl` et `eval/build_report.json`."""
    settings = settings or get_settings()
    chunks = load_chunks(settings.chunks_path)
    rng = random.Random(SEED)
    numeric, dropped = numeric_questions(chunks, settings, rng)
    if not numeric:
        raise RuntimeError(f"Aucune question chiffrée : {QUESTIONS_PATH} n'est pas réécrit.")
    text = text_questions(chunks)
    items = numeric + text
    assign_splits(items)

    EVAL_DIR.mkdir(exist_ok=True)
    with QUESTIONS_PATH.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "seed": SEED,
        "questions": len(items),
        "by_type": dict(Counter(q["type"] for q in items)),
        "by_split": dict(Counter(f"{q['split']}/{q['type']}" for q in items)),
        "by_company": dict(Counter(q["company"] for q in items)),
        "numeric_candidates": len(numeric) + len(dropped),
        "numeric_dropped": dropped,
    }
    BUILD_REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
