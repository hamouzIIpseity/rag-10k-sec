import pytest

from rag10k.config import get_settings
from rag10k.ingestion.download import download_filing


def test_env_overrides_defaults(monkeypatch):
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("QDRANT_COLLECTION", "test_coll")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.top_k == 7
    assert settings.qdrant_collection == "test_coll"
    assert settings.chunks_path.name == "all_chunks.jsonl"


def test_missing_sec_user_agent_gives_clear_error():
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        download_filing("NFLX", "0001065280")


def test_existing_filing_is_skipped_without_network(isolated_settings, monkeypatch):
    raw = isolated_settings.raw_dir
    raw.mkdir(parents=True)
    existing = raw / "AAPL_10K_2025-10-31.htm"
    existing.write_text("<html></html>")

    import rag10k.ingestion.download as download

    def no_network(*args, **kwargs):
        raise AssertionError("aucun appel réseau attendu")

    monkeypatch.setattr(download.requests, "get", no_network)
    assert download_filing("AAPL", "0000320193") == existing


def test_cli_passes_unknown_options_to_streamlit_only(monkeypatch):
    import rag10k.cli as cli

    calls = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd, cwd: calls.append(cmd) or 0)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["app", "--server.headless", "true"])
    assert exit_info.value.code == 0
    assert calls[0][-2:] == ["--server.headless", "true"]
    assert calls[0][1:4] == ["-m", "streamlit", "run"]

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["parse", "--server.headless", "true"])
    assert exit_info.value.code == 2  # option inconnue refusée hors de `app`


def test_cli_eval_subcommands():
    import rag10k.cli as cli

    parser = cli.build_parser()
    args = parser.parse_args(["eval", "retrieval", "--split", "test", "--variants", "dense,bm25"])
    assert args.func is cli._eval_retrieval
    assert (args.split, args.variants) == ("test", "dense,bm25")
    args = parser.parse_args(["eval", "answers"])
    assert args.func is cli._eval_answers and args.split == "dev"
    assert parser.parse_args(["eval", "build"]).func is cli._eval_build
