"""Tests for rag/eval_retrieval.py on a tiny fake index (no model, no network)."""
from __future__ import annotations

import pandas as pd
import pytest

from rag import eval_retrieval
from rag.retrieve import SearchIndex

PASSAGES = pd.DataFrame({
    "passage_id": ["a_p1_c1", "a_p1_c2", "a_p2", "b_p1", "c_p4"],
    "doc_id": ["a", "a", "a", "b", "c"],
    "paragraph": [1, 1, 2, 1, 4],
    "meeting_date": ["2024-06-06", "2024-06-06", "2024-06-06", "2024-07-18", "2024-07-18"],
})
INDEX = SearchIndex(PASSAGES, vectors=None, bm25=None, embedder=None)


def item(**changes) -> dict:
    base = {"item_id": "dev-001", "kind": "single", "qtype": "fact", "origin": "generated", "bank": "ecb",
            "copies_source": False, "answerable": True, "meetings": ["2024-06-06"],
            "gold": [{"doc_id": "a", "paragraph": 2, "hash": "h"}],
            "grades": [{"doc_id": "a", "paragraph": 2, "grade": 2}, {"doc_id": "a", "paragraph": 1, "grade": 1},
                       {"doc_id": "b", "paragraph": 1, "grade": 0}]}
    return base | changes


def test_chunks_collapse_to_their_paragraph():
    assert eval_retrieval.keys_of(INDEX, [0, 1, 2, 0]) == [("a", 1), ("a", 2)]


def test_item_metrics_at_paragraph_level():
    m = eval_retrieval.item_metrics(INDEX, item(), [0, 1, 3, 2])       # gold paragraph a/2 is 3rd distinct
    assert m["hit@1"] == 0.0 and m["hit@5"] == 1.0
    assert m["mrr@10"] == pytest.approx(1 / 3)
    assert m["doc_hit@5"] == 1.0                                       # document a is in the top 5 passages
    assert 0 < m["ndcg@10"] < 1


def test_comparison_needs_gold_from_both_meetings_in_the_top_5():
    comparison = item(kind="comparison", meetings=["2024-06-06", "2024-07-18"],
                      gold=[{"doc_id": "a", "paragraph": 2, "hash": "h"}, {"doc_id": "c", "paragraph": 4, "hash": "h"}])
    assert eval_retrieval.item_metrics(INDEX, comparison, [2, 4])["both_meetings@5"] == 1.0
    assert eval_retrieval.item_metrics(INDEX, comparison, [2, 3])["both_meetings@5"] == 0.0   # b/1 is not gold


def test_unjudged_lists_rows_whose_paragraph_was_never_graded():
    assert eval_retrieval.unjudged(INDEX, item(), [0, 2, 3, 4]) == [4]


def test_summary_compares_each_arm_with_the_first():
    rows = [{"arm": arm, "item_id": f"d{i}", "hit@5": h, "recall@10": h, "ndcg@10": h}
            for arm, hits in (("dense", [0, 1, 0, 1]), ("bm25", [1, 1, 1, 1])) for i, h in enumerate(hits)]
    summary = eval_retrieval.summarize(pd.DataFrame(rows), ["dense", "bm25"], {"dense": [0.1, 0.2], "bm25": [0.3, 0.5]})
    assert summary.loc[0, "hit@5"] == 0.5 and summary.loc[1, "hit@5"] == 1.0
    assert summary.loc[1, "hit@5 vs dense"].startswith("+0.500 [")
    assert summary.loc[1, "p95_s"] == pytest.approx(0.49)


def test_markdown_table():
    text = eval_retrieval.markdown(pd.DataFrame({"arm": ["dense"], "x": [float("nan")]}))
    assert text.splitlines() == ["| arm | x |", "|---|---|", "| dense |  |"]
