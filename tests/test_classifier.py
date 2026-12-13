"""Tests for part C that run without a GPU, a model download or an API key."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from classifier import baselines, build_decisions, data, eval_clf, llm_label, metrics, predict, tone_decisions
from classifier.labels import LABELS, match_key, normalise, parse_label


# ---------------------------------------------------------------- labels and normalisation

def test_label_order_matches_fomc_roberta():
    assert LABELS == ["dovish", "hawkish", "neutral"]   # LABEL_0, LABEL_1, LABEL_2


def test_normalise_and_match_key():
    assert normalise("  The  Committee\nDecided ") == "the committee decided"
    assert match_key("The Committee, today, decided.") == match_key("the committee today decided")


@pytest.mark.parametrize("raw, expected", [
    ("Hawkish", "hawkish"), (" NEUTRAL\n", "neutral"), ("hawkish or dovish", None), ("", None)])
def test_parse_label(raw, expected):
    assert parse_label(raw) == expected


# ---------------------------------------------------------------- LLM labelling

def test_parse_answer_validates_ids_and_labels():
    ids = ["a", "b"]
    ok = '```json\n[{"id": "a", "label": "Hawkish"}, {"id": "b", "label": "neutral"}]\n```'
    assert llm_label.parse_answer(ok, ids) == {"a": "hawkish", "b": "neutral"}
    with pytest.raises(ValueError):
        llm_label.parse_answer('[{"id": "a", "label": "hawkish"}]', ids)              # missing id
    with pytest.raises(ValueError):
        llm_label.parse_answer('[{"id": "a", "label": "up"}, {"id": "b", "label": "neutral"}]', ids)


def test_prompt_contains_definitions_and_every_sentence():
    prompt = llm_label.build_prompt([("s1", "Inflation is too high."), ("s2", "Growth is weak.")])
    assert "hawkish" in prompt and "dovish" in prompt and "Shah" in prompt
    assert '"s1"' in prompt and "Growth is weak." in prompt


def test_corpus_sample_follows_the_handover():
    sample = llm_label.sample_corpus()
    assert 2900 <= len(sample) <= 3000
    assert (sample["text"].str.split().str.len() >= llm_label.MIN_WORDS).all()
    share_fed = (sample["bank"] == "fed").mean()
    assert 0.45 <= share_fed <= 0.55                                     # about 50/50 Fed / ECB
    assert set(sample["sent_id"]) <= set(pd.read_csv(data.DATA / "sentences_train.csv")["sent_id"])
    assert data.test_overlap(sample) == 0
    pd.testing.assert_frame_equal(sample, llm_label.sample_corpus())     # seed 42: same sample


def test_label_rows_batches_caches_resumes_and_retries(tmp_path, monkeypatch):
    common_llm = pytest.importorskip("common.llm", reason="common/llm.py arrives with pull request #3")
    monkeypatch.setenv("LLM_LABEL_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_BASELINE_PROVIDER", "groq")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = {"n": 0, "fail_once": True}

    def fake_complete(prompt, role, system="", max_tokens=800, **kwargs):
        calls["n"] += 1
        items = json.loads(prompt[prompt.index("Sentences:\n") + 11:prompt.index("\n\nAnswer")])
        if calls["fail_once"]:
            calls["fail_once"] = False
            return "not json"                                           # first attempt fails, retried
        return json.dumps([{"id": it["id"], "label": "hawkish"} for it in items])

    monkeypatch.setattr(common_llm, "complete", fake_complete)
    rows = pd.DataFrame({"sent_id": [f"s{i}" for i in range(45)], "text": ["x"] * 45, "bank": ["fed"] * 45})
    cache = tmp_path / "llm_labels.csv"
    out = llm_label.label_rows(rows.head(30), "label", cache, key="sent_id", extra=["bank"])
    assert len(out) == 30 and calls["n"] == 3                           # 2 batches + 1 retry
    assert list(out.columns) == llm_label.COLUMNS
    out = llm_label.label_rows(rows, "label", cache, key="sent_id", extra=["bank"])
    assert len(out) == 45 and calls["n"] == 4                           # resumed: only the last 15


# ---------------------------------------------------------------- data, variants and leakage

@pytest.fixture
def data_dir(tmp_path):
    for name in ("human_train.csv", "human_test.csv", "sentences_train.csv"):
        shutil.copy(data.DATA / name, tmp_path / name)
    sample = llm_label.sample_corpus(600)
    rng = np.random.default_rng(0)
    sample.assign(label=rng.choice(LABELS, len(sample)), provider="test", model="test")[llm_label.COLUMNS] \
        .to_csv(tmp_path / "llm_labels.csv", index=False)
    return tmp_path


def test_variants_share_validation_and_never_contain_test_or_validation(data_dir):
    vals = []
    for variant in data.VARIANTS:
        train, val = data.load_variant(variant, data_dir)
        vals.append(val)
        assert data.test_overlap(train, data_dir) == 0 and data.test_overlap(val, data_dir) == 0
        assert not set(train["text"].map(match_key)) & set(val["text"].map(match_key))
    pd.testing.assert_frame_equal(vals[0], vals[1])
    pd.testing.assert_frame_equal(vals[0], vals[2])
    llm_train, val = data.load_llm_split(data_dir)
    assert abs(len(val) / (len(val) + len(llm_train)) - 0.1) < 0.02


def test_no_test_sentence_in_the_repository_training_files():
    for name in ("sentences_train.csv", "human_train.csv"):
        assert data.test_overlap(pd.read_csv(data.DATA / name)) == 0, name


# ---------------------------------------------------------------- metrics and evaluation

def test_scores_match_sklearn():
    y = ["dovish", "hawkish", "neutral", "neutral"]
    p = ["dovish", "neutral", "neutral", "hawkish"]
    assert metrics.scores(y, p)["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))


def test_bootstrap_and_paired_test():
    rng = np.random.default_rng(1)
    y = rng.choice(LABELS, 400)
    good = np.where(rng.random(400) < 0.9, y, rng.choice(LABELS, 400))
    point, low, high = metrics.bootstrap_ci(y, good, n=200)
    assert low <= point <= high and metrics.bootstrap_ci(y, good, n=200) == (point, low, high)
    result = metrics.paired_bootstrap(y, good, rng.choice(LABELS, 400), n=200)
    assert result["diff"] > 0.3 and result["p_value"] < 0.01


def test_predictions_file_and_one_pass_evaluation(tmp_path):
    test = data.load_test()
    path = tmp_path / "predictions_test.csv"
    rng = np.random.default_rng(2)
    noisy = np.where(rng.random(len(test)) < 0.8, test["label"], rng.choice(LABELS, len(test)))
    baselines.write_predictions("finetuned_llm", test["id"], noisy, path)
    baselines.write_predictions("zero_shot", test["id"], rng.choice(LABELS, len(test)), path)
    preds = pd.read_csv(path)
    assert list(preds.columns) == ["id", "finetuned_llm", "zero_shot"]
    table, md = eval_clf.evaluate(test, preds, retained="finetuned_llm")
    assert set(table["slice"]) == {"all", "fed", "ecb", "ecb_2022+", "fed_2022+ (indicative)"}
    assert table.loc[table.slice == "ecb_2022+", "n"].iloc[0] == 125
    best = table[(table.model == "finetuned_llm") & (table.slice == "all")].iloc[0]
    assert best.macro_f1 > 0.7
    assert any("Confusion matrix" in line for line in md)


# ---------------------------------------------------------------- decisions and tone

def test_parse_rate():
    assert build_decisions.parse_rate("4-1/4") == 4.25
    assert build_decisions.parse_rate("3‑1/2") == 3.5
    assert build_decisions.parse_rate("1/4") == 0.25 and build_decisions.parse_rate("5") == 5.0


def test_decisions_match_known_meetings():
    table = build_decisions.build()
    assert len(table) == 79 and "fed_statement_20250822" not in set(table["doc_id"])
    row = lambda bank, date: table[(table.bank == bank) & (table.meeting_date == date)].iloc[0]
    assert (row("fed", "2022-06-15").decision, row("fed", "2022-06-15").change_bp) == ("hike", 75)
    assert (row("fed", "2024-09-18").decision, row("fed", "2024-09-18").change_bp) == ("cut", -50)
    assert row("ecb", "2022-03-10").decision == "hold"
    assert (row("ecb", "2024-09-12").decision, row("ecb", "2024-09-12").change_bp) == ("cut", -25)
    assert row("ecb", "2026-10-29").decision == "hold"
    assert (row("fed", "2026-12-09").decision, row("fed", "2026-12-09").change_bp) == ("hike", 25)


def test_fallback_to_fomc_roberta_is_logged(monkeypatch, tmp_path, caplog):
    import transformers

    class Dummy:
        def eval(self):
            return self

        def to(self, device):
            return self

    monkeypatch.delenv("CLASSIFIER_MODEL", raising=False)
    monkeypatch.setattr(predict, "LOCAL_MODEL", tmp_path / "no_model")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name, **kw: Dummy())
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained",
                        lambda name, **kw: Dummy())
    predict._load.cache_clear()
    try:
        assert predict.model_name() == predict.FALLBACK
        with caplog.at_level("WARNING", logger="classifier.predict"):
            predict._load(predict.model_name())
        assert "falling back to gtfintechlab/FOMC-RoBERTa" in caplog.text
        caplog.clear()
        monkeypatch.setenv("CLASSIFIER_MODEL", "some-org/some-model")
        with caplog.at_level("WARNING", logger="classifier.predict"):
            predict._load(predict.model_name())
        assert "falling back" not in caplog.text
    finally:
        predict._load.cache_clear()


def test_tone_score_and_classify_format(monkeypatch):
    assert predict.tone_score(["hawkish", "hawkish", "dovish", "neutral"]) == 0.25
    assert predict.tone_score([]) == 0.0
    monkeypatch.setattr(predict, "_probabilities", lambda s, b: [[0.1, 0.7, 0.2]] * len(s))
    out = predict.classify(["a", "b"])
    assert out[0] == {"label": "hawkish", "probs": {"hawkish": 0.7, "neutral": 0.2, "dovish": 0.1}}
    assert predict.document_tone(["a", "b"]) == 1.0 and predict.classify([]) == []


def test_tone_decisions_table():
    sentences = pd.DataFrame({"doc_id": ["d1", "d1", "d2", "d2"], "text": ["up", "up", "down", "flat"]})
    decisions = pd.DataFrame({"bank": ["fed", "fed"], "meeting_date": ["2022-01-01", "2022-02-01"],
                              "decision": ["hike", "cut"], "change_bp": [25, -25], "doc_id": ["d1", "d2"]})
    fake = lambda texts: [{"label": {"up": "hawkish", "down": "dovish"}.get(t, "neutral")} for t in texts]
    table = tone_decisions.compute(sentences, decisions, fake)
    assert list(table["tone"]) == [1.0, -0.5] and table["tone_change"].iloc[1] == -1.5


def test_near_duplicates_of_test_sentences_are_dropped(data_dir):
    test = data.load_test(data_dir)
    fragment = next(t for t in test["text"] if 8 <= len(t.split()) <= 20)
    llm = pd.read_csv(data_dir / "llm_labels.csv")
    extra = pd.DataFrame([{"sent_id": "x1", "text": f"In short, {fragment} as noted before.", "bank": "fed",
                           "label": "neutral", "provider": "test", "model": "test"}] * 20)
    pd.concat([llm, extra]).to_csv(data_dir / "llm_labels.csv", index=False)
    assert data.near_test_overlap(extra, data_dir) == 20
    for variant in data.VARIANTS:
        train, val = data.load_variant(variant, data_dir)
        assert data.near_test_overlap(train, data_dir) == 0 and data.near_test_overlap(val, data_dir) == 0
