"""Tests for the dev-set pipeline: sampling, parsing, flags, blind pairs, the LLM cache. No network."""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone

import pandas as pd
import pytest

from common import llm
from rag import config, corpus, dev_sampling, judge, make_dev_set
from rag.dev_sampling import Spec
from rag.llm_cache import LLMCache, Request, logged_cost

INDEX_BUILT = (config.INDEX_DIR / config.INDEX_FILE).exists()


def meetings_frame(bank: str, dates: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"bank": bank, "meeting_date": dates, "is_meeting": True})


# --------------------------------------------------------------------------- sampling

def test_spread_covers_the_whole_period_and_is_seeded():
    items = list(range(40))
    picks = dev_sampling.spread(items, 8, random.Random(42))
    assert len(picks) == 8 == len(set(picks))
    assert picks[0] < 5 and picks[-1] >= 35                      # evenly over time, not clustered
    assert picks == dev_sampling.spread(items, 8, random.Random(42))
    assert dev_sampling.spread(items[:3], 8, random.Random(42)) == [0, 1, 2]


@pytest.mark.parametrize("text, expected", [
    ("Inflation was 2.4 per cent in May.", True),
    ("raise the key rates by 75 basis points", True),
    ("the target range at 4-1/4 to 4-1/2 percent", True),
    ("In 2024 the Committee met eight times.", False),
])
def test_has_figure_ignores_bare_years(text, expected):
    assert dev_sampling.has_figure(text) is expected


def test_months_without_meeting_skips_a_month_where_a_meeting_started():
    # 31 Jan - 1 Feb 2023: meeting_date is 1 February, but January had a meeting day.
    fed = meetings_frame("fed", ["2022-12-14", "2023-02-01", "2023-03-22", "2023-05-03"])
    assert dev_sampling.months_without_meeting(fed, "fed") == ["April 2023"]


def test_hand_check_sample_is_stratified_and_seeded():
    items = ([{"item_id": f"s{i:02d}", "kind": "single", "qtype": "fact"} for i in range(18)]
             + [{"item_id": f"c{i}", "kind": "comparison", "qtype": "comparison"} for i in range(5)]
             + [{"item_id": f"u{i}", "kind": "unanswerable", "qtype": "advice"} for i in range(4)]
             + [{"item_id": "u9", "kind": "unanswerable", "qtype": "forecast"}])
    sample = dev_sampling.hand_check_sample(items, 1 / 3)
    counts = {prefix: sum(i.startswith(prefix) for i in sample) for prefix in ("s", "c", "u9")}
    assert counts == {"s": 6, "c": 2, "u9": 1}                    # every group represented, ~1/3 of each
    assert sum(i.startswith("u") and i != "u9" for i in sample) == 1
    assert sample == dev_sampling.hand_check_sample(items, 1 / 3)


# --------------------------------------------------------------------------- parsing and flags

@pytest.mark.parametrize("output, expected", [
    ('Here: {"question": "What did the ECB decide?", "answer": "A cut."}',
     {"question": "What did the ECB decide?", "answer": "A cut."}),
    ('{"question": null}', None),
    ('{"question": "unterminated', None),
    ("no json at all", None),
    (None, None),
])
def test_parse_question(output, expected):
    assert make_dev_set.parse_question(output) == expected


def test_copied_words_detects_five_word_copies():
    text = "The Committee decided to maintain the target range for the federal funds rate."
    assert make_dev_set.copied_words("Did the Fed maintain the target range for rates?", text)
    assert not make_dev_set.copied_words("Did the Fed keep its policy rate unchanged?", text)


@pytest.mark.parametrize("output, grade", [("2", 2), (" 0\n", 0), ("1.", 1), ("Grade: 2", None), ("", None),
                                           (None, None)])
def test_parse_grade(output, grade):
    assert judge.parse_grade(output) == grade


@pytest.fixture
def small_passages() -> pd.DataFrame:
    return pd.DataFrame({"passage_id": ["d1_p1", "d1_p2", "d2_p5"], "doc_id": ["d1", "d1", "d2"],
                         "paragraph": [1, 2, 5], "text": ["alpha beta gamma delta", "other text", "third text"]})


PARAGRAPHS = {("d1", 1): "alpha beta gamma delta", ("d1", 2): "other text", ("d2", 5): "third text"}


def test_gold_is_source_plus_grade_two_and_judge_disagreement_is_flagged(small_passages):
    item = {"question": "What about epsilon?"}
    spec = Spec("dev-001", "single", "fact", "ecb", (0,))
    make_dev_set.finish_item(item, spec, [(0, 0), (1, 1), (2, 2)], [1, 2, 0], small_passages, PARAGRAPHS)
    assert [(g["doc_id"], g["paragraph"]) for g in item["gold"]] == [("d1", 1), ("d1", 2)]
    assert item["gold"][0]["hash"] == corpus.text_hash("alpha beta gamma delta")   # full paragraph, as in lookup
    assert item["flags"] == ["judge grades source d1_p1 1"]


def test_absent_detail_answered_elsewhere_is_flagged(small_passages):
    item = {"question": "Which country did the ECB single out?"}
    spec = Spec("dev-002", "unanswerable", "absent_detail", "ecb", (0,))
    make_dev_set.finish_item(item, spec, [(0, 0), (2, 1)], [2, 2], small_passages, PARAGRAPHS)
    assert item["gold"] == []
    assert item["flags"] == ["judge says answered by d2_p5"]     # the source itself does not count


def test_blind_pairs_check_both_judge_classes():
    item = {"pool": [{"passage_id": "src", "rank": 0, "grade": 2}, {"passage_id": "a", "rank": 1, "grade": 1},
                     {"passage_id": "b", "rank": 2, "grade": 2}, {"passage_id": "c", "rank": 3, "grade": 0},
                     {"passage_id": "d", "rank": 1, "grade": 0}]}
    assert make_dev_set.blind_pairs(item, 2, {"src"}) == ["b", "d"]    # best grade-2, then best grade-0
    only_zero = {"pool": [{"passage_id": "x", "rank": 2, "grade": 0}, {"passage_id": "y", "rank": 1, "grade": 0}]}
    assert make_dev_set.blind_pairs(only_zero, 2, set()) == ["y", "x"]


# --------------------------------------------------------------------------- LLM cache

@pytest.fixture
def fake_llm(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_LABEL_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("LLM_LABEL_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASELINE_PROVIDER", raising=False)
    monkeypatch.setenv("LLM_LOG_PATH", str(tmp_path / "calls.jsonl"))
    calls = []

    def complete(prompt, role, system="", max_tokens=800, **_):
        calls.append(prompt)
        if prompt == "fail":
            raise llm.LLMError("quota")
        return f"out:{prompt}"

    monkeypatch.setattr(llm, "complete", complete)
    return calls


def test_cache_pays_each_prompt_once_across_runs(fake_llm, tmp_path):
    path = tmp_path / "cache.jsonl"
    first = LLMCache(path, "label", attempts=1)
    outputs = first.complete_many([Request("q1"), Request("q2"), Request("q1")], workers=1)
    assert outputs == ["out:q1", "out:q2", "out:q1"]
    assert fake_llm == ["q1", "q2"]
    second = LLMCache(path, "label", attempts=1)                       # a new run reads the file
    assert second.complete(Request("q1")) == "out:q1" and fake_llm == ["q1", "q2"]
    assert second.complete(Request("q1", max_tokens=5)) == "out:q1" and len(fake_llm) == 3   # new key


def test_cache_returns_none_for_failures_and_does_not_store_them(fake_llm, tmp_path):
    cache = LLMCache(tmp_path / "cache.jsonl", "label", attempts=1)
    assert cache.complete_many([Request("fail"), Request("ok")], workers=2) == [None, "out:ok"]
    assert cache.cached(Request("fail")) is None


def test_logged_cost_sums_one_role_since_a_time(tmp_path, monkeypatch):
    path = tmp_path / "calls.jsonl"
    monkeypatch.setenv("LLM_LOG_PATH", str(path))
    rows = [("2026-12-09T10:00:00+00:00", "label", 0.5, None), ("2026-12-09T12:00:00+00:00", "label", 0.25, None),
            ("2026-12-09T12:00:01+00:00", "label", None, "LLMError: quota"),
            ("2026-12-09T12:00:02+00:00", "answer", 1.0, None)]
    path.write_text("".join(json.dumps({"ts": ts, "role": role, "cost_usd": cost, "error": error, "input_tokens": 10,
                                        "output_tokens": 1}) + "\n" for ts, role, cost, error in rows))
    totals = logged_cost(datetime(2026, 12, 9, 11, tzinfo=timezone.utc), "label")
    assert totals == {"calls": 2, "failed_calls": 1, "input_tokens": 20, "output_tokens": 2, "cost_usd": 0.25}


# --------------------------------------------------------------------------- real index

@pytest.mark.integration
@pytest.mark.skipif(not INDEX_BUILT, reason="run `python -m rag.build_index` first")
def test_specs_on_the_real_corpus():
    from rag.vector_index import read_vectors

    passages = pd.read_parquet(config.INDEX_DIR / config.PASSAGES_FILE)
    vectors = read_vectors(config.INDEX_DIR / config.INDEX_FILE)
    specs = dev_sampling.all_specs(passages, vectors)
    kinds = {kind: sum(s.kind == kind for s in specs) for kind in ("single", "comparison", "unanswerable")}
    assert kinds == {"single": 4 * config.DEV_SINGLE_PER_CELL, "comparison": 2 * config.DEV_COMPARISONS_PER_BANK,
                     "unanswerable": sum(config.DEV_UNANSWERABLE.values())}
    rows = [r for s in specs for r in s.rows]
    assert len(rows) == len(set(rows))                                # no passage used twice
    assert all(passages.at[r, "is_meeting"] for r in rows)
    for spec in specs:
        if spec.kind == "comparison":
            a, b = spec.rows
            assert passages.at[a, "meeting_date"] < passages.at[b, "meeting_date"]
            assert config.DEV_PAIR_SIMILARITY[0] <= spec.params["similarity"] <= config.DEV_PAIR_SIMILARITY[1]
        if spec.qtype == "no_meeting":
            month = datetime.strptime(spec.params["month"], "%B %Y").strftime("%Y-%m")
            held = passages.loc[(passages["bank"] == spec.bank) & passages["is_meeting"], "meeting_date"].str[:7]
            assert month not in set(held)
    assert specs == dev_sampling.all_specs(passages, vectors)


@pytest.mark.network
@pytest.mark.integration
@pytest.mark.skipif(not INDEX_BUILT, reason="run `python -m rag.build_index` first")
def test_pool_has_the_source_first_and_passages_of_the_source_meeting():
    from rag.retrieve import load_index

    index = load_index()
    p = index.passages
    source = int(p.index[(p["doc_id"] == "ecb_statement_20240606") & p["text"].str.contains("wage")][0])
    pool = judge.build_pool(index, "What did the ECB say about wages in June 2024?", "ecb", ["2024-06-06"], (source,))
    assert pool[0] == (source, 0)
    rows = [row for row, _ in pool]
    assert len(rows) == len(set(rows)) <= 2 * config.POOL_K + 2 * config.POOL_MEETING_K + 1
    assert sum(p.at[r, "meeting_date"] == "2024-06-06" for r in rows) >= config.POOL_MEETING_K
