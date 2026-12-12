"""Tests for rag/eval_retrieval.py on a tiny fake index (no model, no network)."""
from __future__ import annotations

import json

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
    rows = [{"arm": arm, "item_id": f"d{i}", "hit@5": h, "recall@10": h, "doc_hit@5": h, "ndcg@10": h}
            for arm, hits in (("dense", [0, 1, 0, 1]), ("bm25", [1, 1, 1, 1])) for i, h in enumerate(hits)]
    summary = eval_retrieval.summarize(pd.DataFrame(rows), ["dense", "bm25"], {"dense": [0.1, 0.2], "bm25": [0.3, 0.5]})
    assert summary.loc[0, "hit@5"] == 0.5 and summary.loc[1, "hit@5"] == 1.0
    assert summary.loc[1, "compared_with"] == "dense" and summary.loc[1, "Δhit@5"].startswith("+0.500 [")
    assert summary.loc[1, "p95_s"] == pytest.approx(0.49)


def test_markdown_table():
    text = eval_retrieval.markdown(pd.DataFrame({"arm": ["dense"], "x": [float("nan")]}))
    assert text.splitlines() == ["| arm | x |", "|---|---|", "| dense |  |"]


def test_summary_can_compare_variants_with_one_arm():
    rows = [{"arm": arm, "item_id": f"d{i}", "hit@5": h, "recall@10": h, "doc_hit@5": h, "ndcg@10": h}
            for arm, hits in (("rerank", [1, 1]), ("short", [1, 0]), ("small", [0, 0])) for i, h in enumerate(hits)]
    lat = {"rerank": [1.0], "short": [0.5], "small": [0.3]}
    summary = eval_retrieval.summarize(pd.DataFrame(rows), ["rerank", "short", "small"], lat, compare_to="rerank")
    assert pd.isna(summary.loc[0, "compared_with"])
    assert list(summary.loc[1:, "compared_with"]) == ["rerank", "rerank"]
    assert summary.loc[2, "Δhit@5"].startswith("-1.000")


def test_extra_judgments_join_only_the_question_they_were_made_for(tmp_path):
    path = tmp_path / "extra.jsonl"
    rows = [{"item_id": "dev-001", "question": "Q?", "doc_id": "c", "paragraph": 4, "grade": 2},
            {"item_id": "dev-001", "question": "Old wording?", "doc_id": "b", "paragraph": 1, "grade": 2},
            {"item_id": "dev-999", "question": "Q?", "doc_id": "c", "paragraph": 4, "grade": 1}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    items = [item(question="Q?")]
    assert eval_retrieval.add_extra_judgments(items, path) == 1
    assert items[0]["grades"][-1] == {"doc_id": "c", "paragraph": 4, "grade": 2}
    assert eval_retrieval.item_metrics(INDEX, items[0], [4])["hit@1"] == 1.0     # c/4 is now gold
    assert eval_retrieval.add_extra_judgments(items, tmp_path / "missing.jsonl") == 0


def test_comparison_table_per_group():
    rows = [{"arm": arm, "item_id": f"d{i}", "qtype": q, "hit@5": h, "recall@10": h, "doc_hit@5": h, "ndcg@10": h}
            for arm, hits in (("rrf", [0, 0, 1]), ("rerank", [1, 1, 1]))
            for i, (q, h) in enumerate(zip(["fact", "fact", "vague"], hits))]
    out = eval_retrieval.comparison_table(pd.DataFrame(rows), [("rerank", "rrf")], "qtype")
    assert list(out["qtype"]) == ["fact", "vague"] and list(out["n"]) == [2, 1]
    assert out.loc[0, "Δhit@5"].startswith("+1.000") and out.loc[1, "Δhit@5"].startswith("+0.000")
    assert "## rerank vs rrf per question type" in eval_retrieval.extra_tables(pd.DataFrame(rows), ["rrf", "rerank"])


def test_variant_names_parse_into_reranker_settings():
    assert eval_retrieval.VARIANT.match("minilm15_128").groups() == ("minilm", "15", "128", None)
    assert eval_retrieval.VARIANT.match("bge15_128_int8").groups() == ("bge", "15", "128", "_int8")
    assert eval_retrieval.VARIANT.match("bert15_128") is None
    assert callable(eval_retrieval.arm_function("minilm30_256")) and eval_retrieval.arm_function("dense")


def test_summary_reports_a_confidence_interval_per_arm():
    rows = [{"arm": "a", "item_id": f"d{i}", "hit@5": h, "recall@10": h, "doc_hit@5": h, "ndcg@10": h}
            for i, h in enumerate([1, 1, 0, 1])]
    summary = eval_retrieval.summarize(pd.DataFrame(rows), ["a"], {"a": [0.1]})
    low, high = map(float, summary.loc[0, "hit@5 95% CI"].strip("[]").split(", "))
    assert low <= 0.75 <= high
