"""Chiffres : format 10-K, extraction depuis une réponse, comparaison tolérante.

Les 10-K impriment les montants en millions de dollars avec des virgules
("416,161"). Une réponse peut dire "$416,161 million", "$416.2 billion",
"416 161 millions de dollars" ou "$416,161" (chiffre recopié du tableau, en
millions). Tout est ramené en unités de base (dollars) avant de comparer.
"""

import re
from dataclasses import dataclass

SCALES = {
    "thousand": 1e3,
    "thousands": 1e3,
    "k": 1e3,
    "million": 1e6,
    "millions": 1e6,
    "mn": 1e6,
    "mm": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "billions": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "milliard": 1e9,
    "milliards": 1e9,
    "trillion": 1e12,
    "trillions": 1e12,
    "t": 1e12,
}

# Un nombre : 416,161 | 416 161 | 416.2 | 416,2 | 7.46 | 1,234.5
_NUMBER = r"\d{1,3}(?:(?:,|[   ])\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?"
_SCALE = r"(?:thousands?|millions?|milliards?|billions?|trillions?|mn|mm|bn|[kmbt])\b"
_PATTERN = re.compile(
    r"(?P<pre>[$€]|usd\s*)?\s*\(?(?<![\d.,])(?P<num>" + _NUMBER + r")(?![\d]|-[a-z])\)?"
    r"(?:\s*(?P<scale>" + _SCALE + r"))?(?P<pct>\s*\|?\s*(?:%|percent|pour\s?cent))?",
    re.IGNORECASE,
)
# Nombres qui ne sont pas des montants : "Item 7", "Extrait 3", "Note 12"...
_REFERENCE_WORDS = re.compile(
    r"(?:item|extrait|extract|excerpt|note|part|page|section|chunk|source|\[)\s*$",
    re.IGNORECASE,
)
_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|janvier|février|mars|avril"
    r"|mai|juin|juillet|août|septembre|octobre|novembre|décembre)"
)
_MONTH_BEFORE = re.compile(_MONTHS + r"\.?\s*$", re.IGNORECASE)
_MONTH_AFTER = re.compile(r"^\s*(?:er\s+)?" + _MONTHS + r"\b", re.IGNORECASE)


@dataclass(frozen=True)
class Quantity:
    value: float  # en unités de base (dollars, ou dollars par action)
    text: str  # le texte d'origine
    decimals: int  # chiffres après la virgule affichés
    scale: float  # 1, 1e6, 1e9... (multiplicateur appliqué)
    has_currency: bool
    scale_assumed: bool  # True si l'échelle a été supposée (nombre nu)

    @property
    def significant_digits(self) -> int:
        digits = re.sub(r"\D", "", self.text.split("e")[0])
        return len(digits.lstrip("0")) or 1


def format_10k(value: float, unit: str) -> str:
    """Valeur telle qu'un 10-K l'imprime : millions avec virgules, ou BPA à 2 décimales."""
    if unit == "USD/shares":
        return f"{value:.2f}"
    millions = value / 1e6
    if millions != int(millions):
        raise ValueError(f"{value} n'est pas un nombre entier de millions")
    return f"{int(abs(millions)):,}"


def value_pattern(formatted: str) -> re.Pattern:
    """Motif qui trouve "416,161" mais pas "1,416,161" ni "416,1612"."""
    return re.compile(r"(?<![\d,.])" + re.escape(formatted) + r"(?![\d]|[,.]\d)")


def _parse_number(raw: str) -> tuple[float, int]:
    """'416,161' -> (416161, 0) ; '416.2' -> (416.2, 1) ; '416,2' (FR) -> (416.2, 1)."""
    s = raw.replace(" ", " ").replace(" ", " ")
    if re.fullmatch(r"\d{1,3}(?:[ ,]\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "").replace(" ", "")
    elif re.fullmatch(r"\d+,\d+", s):  # virgule décimale à la française
        s = s.replace(",", ".")
    decimals = len(s.split(".")[1]) if "." in s else 0
    return float(s), decimals


def _is_year(raw: str, has_currency: bool, scale: str | None) -> bool:
    return not has_currency and scale is None and re.fullmatch(r"(?:19|20)\d{2}", raw) is not None


def extract_quantities(text: str, bare_scale: float = 1e6) -> list[Quantity]:
    """Montants trouvés dans le texte, dans l'ordre.

    Ignore les années, les pourcentages et les renvois ("Item 7"). Un nombre
    nu d'au moins 1 000 (ex. "416,161") est lu en millions, l'unité des
    tableaux des 10-K : c'est `bare_scale`, et `scale_assumed` le signale.
    """
    found = []
    for match in _PATTERN.finditer(text):
        raw = match.group("num")
        has_currency = match.group("pre") is not None
        scale_word = match.group("scale")
        if match.group("pct"):
            continue
        if _is_year(raw, has_currency, scale_word):
            continue
        before = text[: match.start("num")][-12:]
        if _REFERENCE_WORDS.search(before):
            continue
        if not has_currency and (
            _MONTH_BEFORE.search(before) or _MONTH_AFTER.match(text[match.end("num") :])
        ):
            continue  # jour d'une date : "September 27, 2025", "27 septembre"
        # "M" ou "B" seuls ne comptent comme échelle que collés à un montant en dollars.
        if scale_word and len(scale_word) == 1 and not has_currency:
            scale_word = None
        number, decimals = _parse_number(raw)
        scale, assumed = 1.0, False
        if scale_word:
            scale = SCALES[scale_word.lower()]
        elif number >= 1000 and bare_scale != 1:
            scale, assumed = bare_scale, True
        found.append(
            Quantity(
                value=number * scale,
                text=match.group(0).strip(),
                decimals=decimals,
                scale=scale,
                has_currency=has_currency,
                scale_assumed=assumed,
            )
        )
    return found


def matches(quantity: Quantity, gold: float) -> bool:
    """Vrai si le montant est le chiffre attendu, à l'arrondi affiché près.

    "$416.2 billion" pour 416,161 millions est juste : l'écart (39 M$) est
    sous la demi-unité du dernier chiffre affiché (0,05 Md$). "$420 billion"
    est faux (écart 3,8 Md$ > 0,5 Md$). L'arrondi n'est accepté qu'avec au
    moins 2 chiffres significatifs : "$0.4 trillion" ne compte pas.
    """
    error = abs(quantity.value - gold)
    if error <= 1e-9 * max(abs(gold), 1.0):  # égalité, aux flottants près
        return True
    if quantity.significant_digits < 2:
        return False
    half_unit = 0.5 * 10 ** (-quantity.decimals) * quantity.scale
    return error <= half_unit * (1 + 1e-9)


REFUSAL = re.compile(
    r"not (?:provided|mentioned|available|found|included|specified|disclosed)"
    r"|(?:does not|doesn't|do not|cannot|can't|unable to) (?:contain|include|provide|find|"
    r"mention|determine|answer|specify|see)"
    r"|no (?:specific |exact )?(?:information|data|mention|figure|amount)"
    r"|ne (?:contient|mentionne|fournit|précise|donne) pas|pas d'information"
    r"|aucune (?:information|donnée|mention)|n'est pas (?:mentionné|fourni|disponible|indiqué)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Grade:
    status: str  # "correct", "wrong" ou "unanswered"
    predicted: Quantity | None  # le montant retenu comme réponse
    any_match: bool  # le bon chiffre apparaît quelque part dans la réponse


def grade_numeric(answer: str, gold: float, unit: str) -> Grade:
    """Note une réponse à une question chiffrée.

    Le montant retenu est le premier montant de la réponse qui ressemble à
    une somme (symbole $ ou unité écrite), sinon le premier nombre (années,
    pourcentages, dates et renvois écartés). Si la réponse détaille un calcul
    puis conclut ("So, ... were $308,030"), on lit la conclusion.
    "unanswered" : aucun montant, ou un refus explicite sans le bon chiffre.
    """
    bare_scale = 1.0 if unit == "USD/shares" else 1e6
    conclusion = _CONCLUSION.search(answer)
    if conclusion:
        found = _grade(answer[conclusion.start() :], gold, unit, bare_scale)
        if found is not None:
            return found
    return _grade(answer, gold, unit, bare_scale) or Grade("unanswered", None, False)


# Phrase de conclusion après un détail de calcul.
_CONCLUSION = re.compile(
    r"(?:^|[.\n]\s*)(?:so|therefore|thus|in total|in summary|donc|au total|ainsi)\b,?",
    re.IGNORECASE,
)


def _grade(answer: str, gold: float, unit: str, bare_scale: float) -> Grade | None:
    quantities = extract_quantities(answer, bare_scale=bare_scale)
    if unit == "USD/shares":
        # Un BPA est petit : on écarte les montants en millions/milliards cités à côté.
        quantities = [q for q in quantities if q.scale == 1 and q.value < 1000]
    any_match = any(matches(q, gold) for q in quantities)
    if not quantities:
        return None
    money = [q for q in quantities if q.has_currency or (q.scale != 1 and not q.scale_assumed)]
    first = (money or quantities)[0]
    if matches(first, gold):
        return Grade("correct", first, True)
    if REFUSAL.search(answer) and not any_match:
        return Grade("unanswered", first, False)
    return Grade("wrong", first, any_match)
