"""Tests for part C that run without a GPU, a model download or an API key."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from classifier import baselines, data, evaluate, metrics
from classifier.labels import LABELS, normalise, parse_label


def test_label_order_matches_fomc_roberta():
    # FOMC-RoBERTa and Trillion Dollar Words use 0 dovish, 1 hawkish, 2 neutral.
    assert LABELS == ["dovish", "hawkish", "neutral"]


def test_normalise_lowercases_and_collapses_spaces():
    assert normalise("  The  Committee\nDecided ") == "the committee decided"


@pytest.mark.parametrize("raw, expected", [
    ("Hawkish", "hawkish"), ("dovish.", "dovish"), (" NEUTRAL\n", "neutral"),
    ("hawkish or dovish", None), ("I cannot tell", None), ("", None),
])
def test_parse_label(raw, expected):
    assert parse_label(raw) == expected


def test_test_set_has_stable_ids_and_known_labels():
    test = data.load_test()
    assert list(test["id"]) == list(range(len(test)))
    assert set(test["label"]) <= set(LABELS)


def test_train_val_split_is_fixed_stratified_and_leak_free():
    train, val = data.load_train_val(source="human", seed=1)
    train2, val2 = data.load_train_val(source="human", seed=2)
    pd.testing.assert_frame_equal(val, val2)                 # same validation set for every run
    keys = lambda df: set(df["text"].map(normalise))
    assert not keys(train) & keys(val)
    assert not keys(train) & keys(data.load_test())
    assert set(val["bank"]) == {"fed", "ecb"} and set(val["label"]) == set(LABELS)


def test_scores_match_sklearn():
    y = ["dovish", "hawkish", "neutral", "neutral"]
    p = ["dovish", "neutral", "neutral", "hawkish"]
    assert metrics.scores(y, p)["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert metrics.scores(y, p)["accuracy"] == 0.5


def test_bootstrap_interval_contains_point_and_is_reproducible():
    rng = np.random.default_rng(0)
    y = rng.choice(LABELS, 300)
    p = np.where(rng.random(300) < 0.7, y, rng.choice(LABELS, 300))
    point, low, high = metrics.bootstrap_ci(y, p, n=200)
    assert low <= point <= high
    assert metrics.bootstrap_ci(y, p, n=200) == (point, low, high)


def test_paired_bootstrap_detects_a_clearly_better_system():
    rng = np.random.default_rng(1)
    y = rng.choice(LABELS, 400)
    good = np.where(rng.random(400) < 0.9, y, rng.choice(LABELS, 400))
    bad = rng.choice(LABELS, 400)
    result = metrics.paired_bootstrap(y, good, bad, n=200)
    assert result["diff"] > 0.3 and result["low"] > 0 and result["p_value"] < 0.01
    same = metrics.paired_bootstrap(y, good, good, n=50)
    assert same["diff"] == 0


def test_cpu_baselines_and_evaluation_end_to_end(tmp_path, monkeypatch):
    train, _ = data.load_train_val(source="human")
    test = data.load_test()
    for system in ("majority", "tfidf"):
        baselines.write_predictions(system, test, baselines.SYSTEMS[system](train, test), tmp_path)
    preds = evaluate.load_predictions(test, tmp_path)
    table, md = evaluate.evaluate(test, preds, reference="majority")
    tfidf_all = table[(table.system == "tfidf") & (table.slice == "all")].iloc[0]
    assert tfidf_all.macro_f1 > 0.4                       # far above chance on 3 classes
    assert tfidf_all.vs_ref_diff > 0 and tfidf_all.vs_ref_p_value < 0.05
    assert any(line.startswith("| tfidf |") for line in md)


def test_llm_labeller_parses_caches_and_does_not_cache_errors(tmp_path, monkeypatch):
    common_llm = pytest.importorskip("common.llm", reason="common/llm.py arrives with pull request #3")
    from classifier.llm_tone import ToneLLM

    monkeypatch.setenv("LLM_LABEL_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_BASELINE_PROVIDER", "groq")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def fake_complete(prompt, role, system="", max_tokens=800, **kwargs):
        calls.append(prompt)
        if "flaky" in prompt:
            raise common_llm.LLMError("timeout")
        return "Hawkish." if "tightening" in prompt else "I am not sure"

    monkeypatch.setattr(common_llm, "complete", fake_complete)
    llm = ToneLLM("label", workers=2, cache=tmp_path / "cache.jsonl")
    labels, raw = llm.label(["further tightening is needed", "rates unchanged", "flaky sentence"])
    assert labels == ["hawkish", None, None]
    assert raw[2].startswith("ERROR")
    n = len(calls)
    again = ToneLLM("label", workers=2, cache=tmp_path / "cache.jsonl")   # reloads the cache from disk
    again.label(["further tightening is needed", "rates unchanged", "flaky sentence"])
    assert len(calls) == n + 1                                            # only the error is retried
