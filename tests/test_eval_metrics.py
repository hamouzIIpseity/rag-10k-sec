import json
import random
import re

import pytest

from rag10k.evaluation.dataset import assign_splits, locate_value
from rag10k.evaluation.metrics import (
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize,
    value_at_k,
)

RANKED = ["a", "b", "c", "d", "e"]


def test_hit_recall_and_reciprocal_rank():
    gold = {"c", "z"}
    assert hit_at_k(RANKED, gold, 2) == 0.0
    assert hit_at_k(RANKED, gold, 3) == 1.0
    assert recall_at_k(RANKED, gold, 5) == 0.5
    assert reciprocal_rank(RANKED, gold) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"z"}) == 0.0
    assert recall_at_k(RANKED, set(), 5) == 0.0


def test_value_at_k_reads_the_text():
    texts = ["no number here", "Revenue | $ | 215,938 | $ | 130,497"]
    pattern = re.compile(r"215,938")
    assert value_at_k(texts, pattern, 1) == 0.0
    assert value_at_k(texts, pattern, 2) == 1.0


def test_summarize_skips_missing_metrics():
    rows = [{"hit@1": 1.0, "value@1": 1.0}, {"hit@1": 0.0, "value@1": None}]
    out = summarize(rows, ["hit@1", "value@1"])
    assert out == {"n": 2, "hit@1": 0.5, "value@1": 1.0}


def test_locate_value_needs_a_label_on_the_same_table_row():
    chunks = [
        {"chunk_id": "is", "type": "table", "content": "Total net sales | 416,161 | 391,035"},
        {"chunk_id": "other", "type": "table", "content": "Unrelated line | 416,161"},
        {"chunk_id": "none", "type": "text", "content": "Nothing to see."},
    ]
    labelled, other, excerpt = locate_value(chunks, "416,161", ("net sales",))
    assert labelled == ["is"]
    assert other == ["other"]
    assert excerpt.startswith("Total net sales")


def _items():
    rng = random.Random(0)
    items = []
    for company in ["AAPL", "MSFT"]:
        for i in range(10):
            group = f"{company}-{i}"
            kind = rng.choice(["numeric", "text"])
            items.append({"company": company, "type": kind, "group": group})
            if i % 3 == 0:  # une paraphrase dans le même groupe
                items.append({"company": company, "type": kind, "group": group})
    return items


def test_splits_are_fixed_balanced_and_keep_paraphrases_together():
    first, second = _items(), _items()
    assign_splits(first)
    assign_splits(second)
    assert json.dumps(first) == json.dumps(second)

    by_group = {}
    for item in first:
        assert by_group.setdefault(item["group"], item["split"]) == item["split"]
    for company in ["AAPL", "MSFT"]:
        groups = {i["group"]: i["split"] for i in first if i["company"] == company}
        dev = sum(s == "dev" for s in groups.values())
        assert abs(dev - (len(groups) - dev)) <= 2
