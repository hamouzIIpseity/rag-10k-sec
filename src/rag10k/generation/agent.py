"""Agent à deux outils : SQL pour les chiffres, RAG pour le texte.

Llama 3 n'a pas d'appel d'outils natif. On lui donne la question, le schéma
de la table `facts` (chiffres XBRL du 10-K indexé, voir
`ingestion/xbrl.build_facts_db`) et on lui demande un JSON :
`{"tool": "sql", "query": "SELECT ..."}` ou `{"tool": "rag"}`.

La requête est validée (un seul SELECT sur `facts`, aucun mot-clé
d'écriture), limitée à 20 lignes et exécutée sur une connexion DuckDB en
lecture seule, sans accès aux fichiers. Les lignes reviennent à Llama 3, qui
rédige la réponse. Si le JSON est illisible, si la requête est refusée,
échoue ou ne renvoie rien, on retombe sur le RAG.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from rag10k.config import Settings, get_settings

MAX_ROWS = 20

# Concepts us-gaap les plus utiles. La table en contient ~500 par entreprise ;
# sans cette liste, Llama 3 invente des noms de concepts.
MAIN_CONCEPTS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "GrossProfit",
    "ResearchAndDevelopmentExpense",
    "SellingGeneralAndAdministrativeExpense",
    "OperatingIncomeLoss",
    "IncomeTaxExpenseBenefit",
    "NetIncomeLoss",
    "EarningsPerShareBasic",
    "EarningsPerShareDiluted",
    "CashAndCashEquivalentsAtCarryingValue",
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "NetCashProvidedByUsedInOperatingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsForRepurchaseOfCommonStock",
]

CHOOSE_PROMPT = """You answer questions about the latest annual reports (10-K) of Apple (AAPL), \
Microsoft (MSFT), NVIDIA (NVDA), Amazon (AMZN), Tesla (TSLA), Alphabet (GOOGL) and Meta (META).

You have two tools:
1. "sql": a DuckDB table of financial figures (XBRL facts) from these 10-Ks.
   Table facts(ticker VARCHAR, concept VARCHAR, label VARCHAR, fiscal_year INTEGER,
   period_start DATE, period_end DATE, value DOUBLE, unit VARCHAR, form VARCHAR, filed VARCHAR)
   - concept is a us-gaap name. Main ones: {concepts}.
   - Revenue is 'Revenues' for some companies and \
'RevenueFromContractWithCustomerExcludingAssessedTax' for others: use concept IN (...).
   - fiscal_year is the calendar year in which the fiscal year ends.
   - Flows (income, cash flow) have a period_start; balances (assets, cash) have period_start NULL.
   - value is in units of `unit` ('USD', or 'USD/shares' for per-share figures), not millions.
2. "rag": search the text of the 10-Ks. Use it for anything that is not a reported figure \
(business description, segments, risks, employees, strategy, explanations).

Reply with ONLY one JSON object, no other text:
{{"tool": "sql", "query": "SELECT ticker, concept, fiscal_year, period_end, value, unit \
FROM facts WHERE ..."}}
or
{{"tool": "rag"}}

Examples:
Question: What was Microsoft's net income in fiscal 2024?
{{"tool": "sql", "query": "SELECT ticker, concept, fiscal_year, period_end, value, unit FROM facts \
WHERE ticker = 'MSFT' AND concept = 'NetIncomeLoss' AND fiscal_year = 2024"}}
Question: What are the main risks Microsoft describes for its cloud business?
{{"tool": "rag"}}"""

ANSWER_PROMPT = """You answer a question about a company's 10-K using ONLY the rows below, \
returned by a SQL query on the XBRL facts of the filing. Answer in one or two sentences. \
Copy the amounts exactly as written in the `amount` column. If the rows do not answer the \
question, say so."""

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|pragma|"
    r"install|load|call|set|reset|checkpoint|vacuum|grant|truncate|replace|merge|"
    r"read_csv\w*|read_parquet|read_json\w*|read_text|read_blob|glob)\b",
    re.IGNORECASE,
)
_TABLES = re.compile(r"\b(?:from|join)\s+([\w.\"]+)", re.IGNORECASE)


class UnsafeQuery(ValueError):
    pass


def validate_sql(query: str) -> str:
    """Renvoie la requête, limitée à MAX_ROWS lignes, ou lève UnsafeQuery."""
    q = query.strip().rstrip(";").strip()
    if not q:
        raise UnsafeQuery("requête vide")
    if ";" in q:
        raise UnsafeQuery("une seule instruction")
    if not re.match(r"(?is)^(select|with)\b", q):
        raise UnsafeQuery("SELECT uniquement")
    if "--" in q or "/*" in q:
        raise UnsafeQuery("pas de commentaires")
    bad = _FORBIDDEN.search(q)
    if bad:
        raise UnsafeQuery(f"mot-clé interdit : {bad.group(0)}")
    ctes = {m.lower() for m in re.findall(r"(?i)\b(\w+)\s+as\s*\(", q)}
    tables = {t.strip('"').lower() for t in _TABLES.findall(q)}
    unknown = tables - {"facts"} - ctes
    if unknown or not tables:
        raise UnsafeQuery(f"table inconnue : {', '.join(sorted(unknown)) or 'aucune'}")
    return f"SELECT * FROM ({q}) AS _q LIMIT {MAX_ROWS}"


@dataclass(frozen=True)
class Choice:
    tool: str  # "sql" ou "rag"
    query: str | None = None
    error: str | None = None  # JSON illisible : on retombe sur "rag"


def parse_choice(text: str) -> Choice:
    """Lit le JSON du LLM, même entouré de texte ou d'une clôture ```json."""
    start = text.find("{")
    if start < 0:
        return Choice("rag", error="pas de JSON")
    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as e:
        return Choice("rag", error=f"JSON invalide : {e.msg}")
    tool = str(data.get("tool", "")).lower() if isinstance(data, dict) else ""
    if tool == "sql":
        query = data.get("query")
        if isinstance(query, str) and query.strip():
            return Choice("sql", query.strip())
        return Choice("rag", error="sql sans requête")
    if tool == "rag":
        return Choice("rag")
    return Choice("rag", error=f"outil inconnu : {tool or '?'}")


def format_amount(value: float, unit: str) -> str:
    """Montant au format d'un 10-K, que le LLM recopie tel quel."""
    if unit == "USD":
        return f"${value / 1e6:,.0f} million"
    if unit == "USD/shares":
        return f"${value:.2f} per share"
    return f"{value:,.0f} {unit}"


def rows_block(columns: list[str], rows: list[tuple]) -> str:
    out = []
    for row in rows:
        d = dict(zip(columns, row, strict=True))
        if "value" in d and isinstance(d["value"], int | float):
            d["amount"] = format_amount(float(d.pop("value")), str(d.get("unit", "")))
        out.append(", ".join(f"{k}={v}" for k, v in d.items()))
    return "\n".join(out)


Chat = Callable[[list[dict]], str]  # messages -> texte (Llama 3, en cache dans l'éval)


@dataclass
class AgentResult:
    answer: str
    tool: str  # outil réellement utilisé : "sql" ou "rag"
    choice: Choice
    query: str | None = None
    rows: list[tuple] = field(default_factory=list)
    fallback: str | None = None  # raison du repli sur le RAG
    context_ids: list[str] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        chat: Chat,
        rag: Callable[[str], dict],
        settings: Settings | None = None,
        connection=None,
    ):
        self.chat = chat
        self.rag = rag  # question -> {"answer": ..., "context_ids": [...]}
        self.settings = settings or get_settings()
        self._con = connection

    @property
    def con(self):
        if self._con is None:
            import duckdb

            from rag10k.ingestion.xbrl import facts_db_path

            path = facts_db_path(self.settings)
            if not path.exists():
                raise FileNotFoundError(f"{path} absent : lancer `uv run rag10k facts-db`")
            self._con = duckdb.connect(
                str(path), read_only=True, config={"enable_external_access": False}
            )
        return self._con

    def choose(self, question: str) -> Choice:
        system = CHOOSE_PROMPT.format(concepts=", ".join(MAIN_CONCEPTS))
        text = self.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Question: {question}"},
            ]
        )
        return parse_choice(text)

    def run_sql(self, query: str) -> tuple[list[str], list[tuple]]:
        cursor = self.con.execute(validate_sql(query))
        return [d[0] for d in cursor.description], cursor.fetchall()

    def answer(self, question: str) -> AgentResult:
        choice = self.choose(question)
        fallback = choice.error
        if choice.tool == "sql":
            try:
                columns, rows = self.run_sql(choice.query)
            except Exception as e:  # UnsafeQuery ou erreur DuckDB
                fallback = f"SQL refusé ou en échec : {e}".splitlines()[0][:200]
            else:
                if rows:
                    text = self.chat(
                        [
                            {"role": "system", "content": ANSWER_PROMPT},
                            {
                                "role": "user",
                                "content": f"Rows:\n{rows_block(columns, rows)}\n\n"
                                f"Question: {question}",
                            },
                        ]
                    )
                    return AgentResult(text, "sql", choice, choice.query, rows)
                fallback = "SQL sans résultat"
        out = self.rag(question)
        return AgentResult(
            out["answer"],
            "rag",
            choice,
            choice.query,
            fallback=fallback,
            context_ids=out.get("context_ids", []),
        )
