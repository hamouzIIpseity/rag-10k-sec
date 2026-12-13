import duckdb
import pytest

from rag10k.generation.agent import (
    MAX_ROWS,
    Agent,
    UnsafeQuery,
    format_amount,
    parse_choice,
    validate_sql,
)


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE facts",
        "SELECT 1; DELETE FROM facts",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM other_table",
        "SELECT * FROM facts -- comment",
        "COPY facts TO 'x.csv'",
        "ATTACH 'x.db'",
        "",
        "SELECT * FROM range(10)",
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM facts, duckdb_settings()",
        "SELECT * FROM facts, range(5) r",
        "SELECT * FROM facts, other_table",
        "SELECT (SELECT count(*) FROM duckdb_settings()) FROM facts",
        "SELECT * FROM main.facts",
        "SELECT 1",
    ],
)
def test_validate_sql_rejects(query):
    with pytest.raises(UnsafeQuery):
        validate_sql(query)


def test_validate_sql_accepts_select_and_cte_and_adds_limit():
    q = validate_sql("SELECT value FROM facts WHERE ticker = 'AAPL';")
    assert q.endswith(f"LIMIT {MAX_ROWS}") and "AAPL" in q
    validate_sql("WITH x AS (SELECT * FROM facts) SELECT * FROM x")
    validate_sql("SELECT EXTRACT(YEAR FROM period_end) AS y, value FROM facts")
    validate_sql("SELECT value FROM facts WHERE label ILIKE '%income from operations%'")
    validate_sql("SELECT value FROM facts WHERE label = 'a;b'")


@pytest.mark.parametrize(
    ("text", "tool", "has_error"),
    [
        ('{"tool": "rag"}', "rag", False),
        (
            'Here you go:\n```json\n{"tool": "sql", "query": "SELECT 1 FROM facts"}\n```',
            "sql",
            False,
        ),
        ('{"tool": "SQL", "query": "SELECT 1 FROM facts"} trailing', "sql", False),
        ('{"tool": "sql"}', "rag", True),
        ('{"tool": "web"}', "rag", True),
        ("I would use SQL.", "rag", True),
        ('{"tool": "sql", "query": "SELECT', "rag", True),
    ],
)
def test_parse_choice(text, tool, has_error):
    choice = parse_choice(text)
    assert choice.tool == tool
    assert (choice.error is not None) == has_error


def test_format_amount_matches_10k_style():
    assert format_amount(391035000000.0, "USD") == "$391,035 million"
    assert format_amount(6.08, "USD/shares") == "$6.08 per share"


def _con():
    con = duckdb.connect()
    con.execute("CREATE TABLE facts (ticker VARCHAR, concept VARCHAR, value DOUBLE, unit VARCHAR)")
    con.execute("INSERT INTO facts VALUES ('AAPL', 'NetIncomeLoss', 112010000000, 'USD')")
    return con


def _agent(choice_json: str):
    calls = []

    def chat(messages):
        calls.append(messages)
        return choice_json if len(calls) == 1 else "Net income was $112,010 million."

    agent = Agent(chat, lambda q: {"answer": "from rag", "context_ids": ["c1"]}, connection=_con())
    return agent, calls


def test_agent_sql_path_sends_rows_back_to_llm():
    agent, calls = _agent('{"tool": "sql", "query": "SELECT * FROM facts WHERE ticker = \'AAPL\'"}')
    res = agent.answer("Apple net income?")
    assert res.tool == "sql" and res.fallback is None
    assert "$112,010 million" in calls[1][1]["content"]


@pytest.mark.parametrize(
    "choice",
    [
        '{"tool": "sql", "query": "SELECT * FROM facts WHERE ticker = \'TSLA\'"}',  # vide
        '{"tool": "sql", "query": "SELECT nope FROM facts"}',  # erreur DuckDB
        '{"tool": "sql", "query": "DROP TABLE facts"}',  # refusée
        "not json",
    ],
)
def test_agent_falls_back_to_rag(choice):
    agent, _ = _agent(choice)
    res = agent.answer("q")
    assert res.tool == "rag" and res.answer == "from rag" and res.fallback


def test_facts_connection_is_read_only_with_memory_limit(isolated_settings):
    path = isolated_settings.data_dir / "facts.duckdb"
    path.parent.mkdir(parents=True)
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE facts AS SELECT 'AAPL' AS ticker FROM range(50)")
    con.close()
    agent = Agent(lambda m: "", lambda q: {})
    assert agent.con.execute("SELECT current_setting('memory_limit')").fetchone()[0] == "244.1 MiB"
    columns, rows = agent.run_sql("SELECT ticker FROM facts")
    assert columns == ["ticker"] and len(rows) == MAX_ROWS
    with pytest.raises(duckdb.Error):
        agent.con.execute("DELETE FROM facts")
    agent.con.close()
