import pytest

from rag10k.evaluation.numbers import (
    extract_quantities,
    format_10k,
    grade_numeric,
    matches,
    value_pattern,
)

APPLE_SALES = 416_161e6


def test_format_like_a_10k():
    assert format_10k(416_161e6, "USD") == "416,161"
    assert format_10k(9_265e6, "USD") == "9,265"
    assert format_10k(7.46, "USD/shares") == "7.46"
    with pytest.raises(ValueError):
        format_10k(1_234_567.0, "USD")


def test_value_pattern_does_not_match_inside_a_bigger_number():
    pattern = value_pattern("416,161")
    assert pattern.search("Total net sales | 416,161 | 391,035")
    assert pattern.search("$416,161 million")
    assert not pattern.search("1,416,161")
    assert not pattern.search("416,1612")
    assert not pattern.search("416,161,000")
    assert not value_pattern("7.46").search("17.46")


@pytest.mark.parametrize(
    "text",
    [
        "Apple's total net sales were $416,161 million.",
        "Total net sales were $416.2 billion in fiscal 2025.",
        "$416.16 billion",
        "416,161 million dollars",
        "Le chiffre d'affaires est de 416 161 millions de dollars.",
        "Les ventes nettes atteignent 416,2 milliards de dollars.",
        "$416B",
        "Total net sales: $416,161",  # nombre nu du tableau, en millions
    ],
)
def test_equivalent_formats_match(text):
    first = extract_quantities(text)[0]
    assert matches(first, APPLE_SALES), (text, first)


@pytest.mark.parametrize(
    "text",
    [
        "$391,035 million",  # l'année précédente
        "$416 million",
        "$0.4 trillion",  # trop arrondi pour compter
        "$420 billion",
    ],
)
def test_wrong_or_too_rounded_values_do_not_match(text):
    assert not matches(extract_quantities(text)[0], APPLE_SALES)


def test_rounding_is_judged_on_the_digits_shown():
    nvda_capex_2024 = 1_069e6
    assert matches(extract_quantities("$1.1 billion")[0], nvda_capex_2024)
    assert not matches(extract_quantities("$1 billion")[0], nvda_capex_2024)


def test_years_dates_percents_and_references_are_skipped():
    text = (
        "For the fiscal year ended September 27, 2025 (Item 7, Extrait 3), net sales grew 6% "
        "to $416.2 billion according to the Form 10-K."
    )
    values = [q.value for q in extract_quantities(text)]
    assert values == [pytest.approx(416.2e9)]


def test_grade_takes_the_first_amount_and_reports_any_match():
    answer = "Net sales were $391,035 million in 2024 and $416,161 million in 2025."
    grade = grade_numeric(answer, APPLE_SALES, "USD")
    assert grade.status == "wrong"
    assert grade.any_match

    grade = grade_numeric("In fiscal 2025, net sales were $416,161 million.", APPLE_SALES, "USD")
    assert grade.status == "correct"


def test_grade_prefers_money_over_stray_numbers():
    answer = "According to excerpt 2 of 5, net sales were $416,161 million."
    assert grade_numeric(answer, APPLE_SALES, "USD").status == "correct"


def test_grade_eps_ignores_amounts_in_millions():
    answer = "Net income was $112,010 million, or $7.46 per diluted share."
    assert grade_numeric(answer, 7.46, "USD/shares").status == "correct"
    assert grade_numeric("Diluted EPS was 7.46.", 7.46, "USD/shares").status == "correct"
    assert grade_numeric("Diluted EPS was $7.49.", 7.46, "USD/shares").status == "wrong"


def test_unanswered():
    no_number = "The context does not contain Apple's net sales for fiscal 2025."
    assert grade_numeric(no_number, APPLE_SALES, "USD").status == "unanswered"
    refusal = "The provided context does not include 2025 figures; it only shows $391,035 million."
    assert grade_numeric(refusal, APPLE_SALES, "USD").status == "unanswered"


def test_grade_reads_the_conclusion_after_a_breakdown():
    answer = (
        "In the table we see:\nTotal current liabilities: $176,392\n"
        "Total non-current liabilities: $131,638\n\n"
        "So, Apple's total liabilities at the end of fiscal 2024 were $308,030."
    )
    assert grade_numeric(answer, 308_030e6, "USD").status == "correct"


def test_table_percentages_and_vague_refusals_are_not_answers():
    answer = (
        "There is no specific revenue figure mentioned. The table shows "
        '"Revenue | 100.0 | % | 100.0 | %".'
    )
    grade = grade_numeric(answer, 215_938e6, "USD")
    assert grade.status == "unanswered"
    assert grade.predicted is None


def test_filed_dates_come_from_chunks_without_raw_files(isolated_settings):
    import json

    from rag10k.evaluation.dataset import filed_dates

    path = isolated_settings.chunks_path
    path.parent.mkdir(parents=True)
    rows = [
        {"chunk_id": "a", "source_file": "AAPL_10K_2025-10-31.htm", "content": "x"},
        {"chunk_id": "b", "source_file": "MSFT_10K_2025-07-30.htm", "content": "y"},
        {"chunk_id": "c", "source_file": "notes.txt", "content": "z"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert filed_dates(isolated_settings) == {"AAPL": "2025-10-31", "MSFT": "2025-07-30"}


def test_facts_db_refuses_to_overwrite_with_nothing(isolated_settings):
    import pytest

    from rag10k.ingestion.xbrl import build_facts_db, facts_db_path

    db = facts_db_path(isolated_settings)
    db.parent.mkdir(parents=True)
    db.write_bytes(b"committed")
    with pytest.raises(FileNotFoundError):
        build_facts_db(isolated_settings)
    assert db.read_bytes() == b"committed"
