import json

from rag10k.companies import CompanyAliases


def test_google_maps_to_googl():
    companies = CompanyAliases()
    assert companies.single_ticker("What was Google's operating income?") == "GOOGL"
    assert companies.single_ticker("Alphabet capital expenditures") == "GOOGL"


def test_whole_words_only():
    companies = CompanyAliases()
    # "aws" dans "laws", "meta" dans "metadata" : pas des entreprises.
    assert companies.mentioned("Which laws and metadata rules apply to Tesla?") == {"TSLA"}
    # Un alias finissant par un point ("alphabet inc.") doit quand même matcher.
    companies.register("XYZ", ["xyz holdings, inc."])
    assert companies.single_ticker("Debt of XYZ Holdings, Inc. in 2025") == "XYZ"


def test_comparison_returns_no_single_ticker():
    companies = CompanyAliases()
    question = "Compare Apple and Microsoft R&D spending"
    assert companies.mentioned(question) == {"AAPL", "MSFT"}
    assert companies.single_ticker(question) is None
    assert companies.single_ticker("What is the inflation outlook?") is None


def test_aliases_file_is_merged_not_replacing(tmp_path):
    path = tmp_path / "company_aliases.json"
    path.write_text(json.dumps({"GOOGL": ["alphabet inc."], "JPM": ["jpmorgan"]}))
    companies = CompanyAliases(path)
    assert companies.single_ticker("google cloud revenue") == "GOOGL"  # alias de base gardé
    assert companies.single_ticker("JPMorgan net interest income") == "JPM"


def test_register_persists_to_file(tmp_path):
    path = tmp_path / "company_aliases.json"
    CompanyAliases(path).register("nflx", ["netflix, inc.", "netflix"])
    saved = json.loads(path.read_text())
    assert "netflix" in saved["NFLX"] and "nflx" in saved["NFLX"]
    assert CompanyAliases(path).single_ticker("Netflix subscribers") == "NFLX"


def test_repo_aliases_file_includes_google():
    from rag10k.config import PROJECT_ROOT

    saved = json.loads((PROJECT_ROOT / "data" / "company_aliases.json").read_text())
    assert "google" in saved["GOOGL"]
