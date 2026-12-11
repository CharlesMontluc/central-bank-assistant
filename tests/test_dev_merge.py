"""Tests for rag/dev_merge.py: decisions, judge agreement and the blind test-overlap removal."""
from __future__ import annotations

import pandas as pd
import pytest

from rag import dev_merge


def item(item_id: str, kind: str = "single", question: str = "What did the ECB say about wages?", pool=None) -> dict:
    return {"item_id": item_id, "kind": kind, "qtype": "fact", "bank": "ecb", "question": question,
            "meetings": ["2024-06-06"], "copies_source": False, "trap_note": "",
            "gold": [] if kind == "unanswerable" else [{"doc_id": "ecb_statement_20240606", "paragraph": 7,
                                                        "hash": "h"}],
            "pool": pool or [{"passage_id": "ecb_statement_20240606_p7", "rank": 0, "grade": 2},
                             {"passage_id": "ecb_account_20240704_p12_c2", "rank": 1, "grade": 1},
                             {"passage_id": "ecb_account_20240704_p12_c1", "rank": 2, "grade": 2},
                             {"passage_id": "fed_minutes_20240612_p3", "rank": 3, "grade": 0}]}


def write_decisions(tmp_path, rows) -> str:
    path = tmp_path / "q.csv"
    frame = pd.DataFrame(rows, columns=["item_id", "decision", "edited_question"])
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_read_decisions_rejects_unknown_and_empty_edits(tmp_path):
    good = write_decisions(tmp_path, [["dev-001", "Keep ", ""], ["dev-002", "edit", "New question?"]])
    assert dev_merge.read_decisions(good) == {"dev-001": ("keep", ""), "dev-002": ("edit", "New question?")}
    bad = write_decisions(tmp_path, [["dev-001", "", ""], ["dev-002", "edit", ""]])
    with pytest.raises(ValueError, match="dev-001.*\n.*dev-002: edit without"):
        dev_merge.read_decisions(bad)


def test_merge_applies_decisions_and_marks_origin():
    items = [item("dev-001"), item("dev-002"), item("dev-003"), item("dev-004", kind="unanswerable")]
    decisions = {"dev-001": ("keep", ""), "dev-002": ("edit", "Edited?"), "dev-003": ("drop", "")}
    result = dev_merge.merge(items, decisions)
    by_id = {r["item_id"]: r for r in result["records"]}
    assert set(by_id) == {"dev-001", "dev-002", "dev-004"}
    assert by_id["dev-002"]["question"] == "Edited?" and by_id["dev-002"]["edited"]
    assert by_id["dev-001"]["origin"] == by_id["dev-002"]["origin"] == "hand_verified"
    assert by_id["dev-004"]["origin"] == "generated" and by_id["dev-004"]["answerable"] is False
    # paragraph-level grades: the best grade over the chunks of one paragraph; judged zeros are kept
    assert by_id["dev-001"]["grades"] == [{"doc_id": "ecb_account_20240704", "paragraph": 12, "grade": 2},
                                          {"doc_id": "ecb_statement_20240606", "paragraph": 7, "grade": 2},
                                          {"doc_id": "fed_minutes_20240612", "paragraph": 3, "grade": 0}]
    assert result["summary"]["dropped_by_hand"] == 1 and result["summary"]["dev_items"] == 3


def test_judge_agreement_counts():
    items = [item("dev-001")]
    relevance = pd.DataFrame({"pair_id": ["p1", "p2", "p3"], "item_id": ["dev-001"] * 3,
                              "passage_id": ["ecb_account_20240704_p12_c1", "ecb_account_20240704_p12_c2",
                                             "fed_minutes_20240612_p3"],
                              "relevant": [2, 2.0, 0]})
    out = dev_merge.judge_agreement(items, relevance)      # (human, judge): (2, 2), (2, 1), (0, 0)
    assert out["pairs"] == 3 and out["exact_agreement"] == pytest.approx(0.667, abs=1e-3)
    assert out["binary_agreement"] == 1.0 and out["kappa_binary"] == 1.0 and out["scale"] == "3 grades"
    assert out["judge_2_confirmed_by_human"] == "1/1" and out["human_2_missed_by_judge"] == "1/2"
    with pytest.raises(ValueError, match="p1"):
        dev_merge.judge_agreement(items, relevance.assign(relevant=["", 2, 0]))


def test_judge_agreement_without_any_human_2_is_effectively_binary():
    relevance = pd.DataFrame({"pair_id": ["p1", "p2", "p3", "p4"], "item_id": ["dev-001"] * 4,
                              "passage_id": ["ecb_account_20240704_p12_c1", "ecb_account_20240704_p12_c2",
                                             "fed_minutes_20240612_p3", "ecb_statement_20240606_p7"],
                              "relevant": ["1", "1", "0", "0"]})   # (human, judge): (1, 2), (1, 1), (0, 0), (0, 2)
    out = dev_merge.judge_agreement([item("dev-001")], relevance)
    assert out["human_grades_used"] == [0, 1] and out["scale"].startswith("effectively binary")
    assert out["binary_agreement"] == 0.75 and out["exact_agreement"] == 0.5
    # relevant: human T T F F, judge T T F T -> chance (0.5 * 0.75 + 0.5 * 0.25) = 0.5 -> kappa 0.5
    assert out["kappa_binary"] == pytest.approx(0.5)
    assert out["judge_2_rated_relevant_by_human"] == "1/2" and "judge_2_confirmed_by_human" not in out
    assert out["confusion_human_by_judge"] == {"human 0": {"judge 0": 1, "judge 1": 0, "judge 2": 1},
                                               "human 1": {"judge 0": 0, "judge 1": 1, "judge 2": 1},
                                               "human 2": {"judge 0": 0, "judge 1": 0, "judge 2": 0}}


def test_items_overlapping_the_test_set_are_removed():
    records = [dev_merge.dev_record(item("dev-001"), None),
               dev_merge.dev_record(item("dev-002", question="How did Fed minutes describe housing?",
                                         pool=[{"passage_id": "fed_minutes_20240612_p3", "rank": 0, "grade": 2}])
                                    | {"gold": []}, None)]
    questions = [{"question": "Something else entirely", "gold_paragraphs": [{"doc_id": "ecb_statement_20240606",
                                                                             "paragraph": 7}]},
                 {"question": "How did the Fed minutes describe housing?", "gold_paragraphs": []}]
    assert dev_merge.overlap_with_questions(records, questions) == {"dev-001", "dev-002"}
    assert dev_merge.overlap_with_questions(records, [{"question": "Unrelated", "gold_paragraphs": []}]) == set()


def test_review_drops_are_removed_with_their_reason():
    items = [item("dev-001"), item("dev-098", kind="unanswerable")]
    result = dev_merge.merge(items, {})
    assert [r["item_id"] for r in result["records"]] == ["dev-001"]
    assert "gold label wrong" in result["summary"]["dropped_after_review"]["dev-098"]
    assert len(dev_merge.merge(items, {}, drops={})["records"]) == 2
