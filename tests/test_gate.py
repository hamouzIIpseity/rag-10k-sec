import json
import shutil

from rag10k.evaluation import gate
from rag10k.evaluation.dataset import load_questions


def _questions():
    return {q["id"]: q for q in load_questions(split="test") if q["type"] == "numeric"}


def test_committed_results_match_caches_and_xbrl():
    cached = gate.cached_answers()
    assert gate.check_results("answers_test", _questions(), cached) == []
    assert gate.check_results("agent_test", _questions(), cached) == []


def test_tampered_result_is_caught(tmp_path, monkeypatch):
    path = tmp_path / "answers_test.json"
    shutil.copy(gate.RESULTS_DIR / "answers_test.json", path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["systems"][0]["rows"][0]["answer"] = "The amount was $1 million."
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(gate, "RESULTS_DIR", tmp_path)
    errors = gate.check_results("answers_test", _questions(), gate.cached_answers())
    assert any("absente des caches" in e for e in errors)
