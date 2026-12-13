"""Tests for rag/rag.py: the answer() contract with a fake index and a fake LLM (no network, no model)."""
from __future__ import annotations

import time

import pandas as pd
import pytest

from common import llm
from rag import config, rag
from rag.query import Calendar
from rag.retrieve import Hit, SearchIndex

PASSAGES = pd.DataFrame({
    "passage_id": [f"ecb_statement_20261029_p{i}" for i in range(1, 7)],
    "doc_id": "ecb_statement_20261029", "bank": "ecb", "doc_type": "statement", "meeting_date": "2026-10-29",
    "is_meeting": True, "paragraph": range(1, 7), "text": [f"Passage text {i}." for i in range(1, 7)],
    "url": "https://www.ecb.europa.eu/x", "title": "ECB monetary policy statement, meeting of 29 October 2026",
})
INDEX = SearchIndex(PASSAGES, vectors=None, bm25=None, embedder=None, texts=list(PASSAGES["text"]))
CALENDAR = Calendar({"ecb": ["2026-10-29"], "fed": ["2026-10-28"]})
HITS = [Hit(i, 0.9 - 0.1 * i) for i in range(6)]


@pytest.fixture
def fake(monkeypatch):
    calls = {"llm": [], "retrieve": 0}
    monkeypatch.setattr(rag, "_pipeline", lambda: (INDEX, CALENDAR))

    def retrieve(index, question, plan, extra_queries=(), reranker=None, n=None, use_reranker=True):
        calls["retrieve"] += 1
        calls["extra_queries"], calls["n"] = extra_queries, n
        return calls.get("hits", HITS)

    monkeypatch.setattr(rag, "_state", {})

    monkeypatch.setattr(rag, "retrieve", retrieve)
    calls["reply"] = "Rates were kept unchanged [1, 2] and growth slowed [3][9]."

    calls["prepared"] = []
    monkeypatch.setattr(llm, "prepare", lambda role: calls["prepared"].append(role))

    def complete(prompt, role, system="", max_tokens=800, *, timeout=None, budget_s=None):
        calls["llm"].append({"prompt": prompt, "role": role, "timeout": timeout, "budget_s": budget_s})
        reply = calls["reply"]
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply()
        return reply

    monkeypatch.setattr(llm, "complete", complete)
    return calls


def test_answered_returns_five_citations_in_order_and_clean_references(fake):
    out = rag.answer("What did the ECB decide?", "ECB")
    assert set(out) == {"answer", "refused", "citations", "error"}
    assert out["refused"] is False and out["error"] is None
    assert out["answer"] == "Rates were kept unchanged [1][2] and growth slowed [3]."   # [9] does not exist
    assert [c["paragraph"] for c in out["citations"]] == [1, 2, 3, 4, 5]
    first = out["citations"][0]
    assert set(first) == {"doc_id", "bank", "doc_type", "meeting_date", "paragraph", "text", "url", "score"}
    assert first["score"] == pytest.approx(0.9) and isinstance(first["paragraph"], int)
    assert fake["llm"][0]["role"] == "answer"
    first_passage = "[1] (ECB, monetary policy statement, meeting 2026-10-29, para 1) Passage text 1."
    assert first_passage in fake["llm"][0]["prompt"]


def test_not_in_documents_is_a_refusal_without_citations(fake):
    fake["reply"] = "NOT_IN_DOCUMENTS"
    out = rag.answer("What did the ECB say about stablecoins?")
    assert out["refused"] is True and out["citations"] == [] and out["error"] is None


def test_llm_failure_sets_error_and_still_returns_the_passages(fake):
    fake["reply"] = llm.LLMError("quota exceeded")
    out = rag.answer("What did the ECB decide?")
    assert out["refused"] is False and "quota exceeded" in out["error"] and len(out["citations"]) == 5


def test_slow_llm_is_cut_at_the_deadline(fake, monkeypatch):
    monkeypatch.setattr(config, "ANSWER_DEADLINE_S", 1.0)
    monkeypatch.setattr(config, "ANSWER_MIN_LLM_S", 0.1)
    fake["reply"] = lambda: time.sleep(3) or "late"
    start = time.perf_counter()
    out = rag.answer("What did the ECB decide?")
    assert time.perf_counter() - start < 2.0
    assert "did not answer within" in out["error"] and len(out["citations"]) == 5


def test_the_llm_gets_the_time_left_as_its_whole_budget(fake):
    rag.answer("What did the ECB decide?")
    (call,) = fake["llm"]
    assert call["timeout"] is None                                  # no per-attempt timeout with SDK retries
    assert config.ANSWER_MIN_LLM_S <= call["budget_s"] <= config.ANSWER_DEADLINE_S


def test_gate_refuses_without_calling_the_llm(fake, monkeypatch):
    fake["hits"] = [Hit(0, config.GATE_THRESHOLD / 2)]
    out = rag.answer("What did the ECB say about the weather?")
    assert out["refused"] is True and out["citations"] == [] and fake["llm"] == []


def test_step_a_refusal_skips_retrieval_and_llm(fake):
    out = rag.answer("What did the Bank of England decide?")
    assert out["refused"] is True and "not covered" in out["answer"]
    assert fake["retrieve"] == 0 and fake["llm"] == []


@pytest.mark.parametrize("question, bank, refused, error", [("  ", "All", True, None),
                                                            ("What did the ECB decide?", "BoE", False, "unknown bank")])
def test_bad_input(fake, question, bank, refused, error):
    out = rag.answer(question, bank)
    assert out["refused"] is refused and (error in out["error"] if error else out["error"] is None)


def test_answer_never_raises(monkeypatch):
    monkeypatch.setattr(rag, "_pipeline", lambda: (_ for _ in ()).throw(RuntimeError("index missing")))
    out = rag.answer("What did the ECB decide?")
    assert out == {"answer": "", "refused": False, "citations": [],
                   "error": "internal error: RuntimeError: index missing"}


def test_rewrite_adds_a_query_only_when_enabled(fake, monkeypatch):
    from rag import rewrite

    monkeypatch.setattr(rewrite, "rewrite", lambda question, timeout: ("ECB policy rate decision", "rewritten"))
    rag.answer("What did the ECB decide?")
    assert fake["extra_queries"] == ()
    monkeypatch.setattr(config, "USE_REWRITE", True)
    trace = rag.answer_debug("What did the ECB decide?")
    assert fake["extra_queries"] == ("ECB policy rate decision",) and trace["rewrite"]["note"] == "rewritten"


def test_merge_groups_puts_both_meetings_in_the_top_5():
    june = [Hit(1, 0.99), Hit(2, 0.98), Hit(3, 0.97), Hit(4, 0.96)]
    sept = [Hit(11, 0.5), Hit(12, 0.4), Hit(13, 0.3)]
    top5 = [h.row for h in rag.merge_groups([june, sept], 5)[:5]]
    assert {1, 2} <= set(top5) and {11, 12} <= set(top5)


@pytest.mark.network
@pytest.mark.integration
@pytest.mark.skipif(not (config.INDEX_DIR / config.INDEX_FILE).exists(), reason="run `python -m rag.build_index` first")
def test_real_pipeline_filters_to_the_named_meeting_and_survives_an_llm_failure(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: (_ for _ in ()).throw(llm.LLMError("no key in tests")))
    out = rag.answer("What did the ECB decide at its October 2026 meeting?", "All")
    assert out["error"] and not out["refused"] and len(out["citations"]) == config.ANSWER_TOP_K
    assert {c["meeting_date"] for c in out["citations"]} == {"2026-10-29"}
    assert all(0.0 <= c["score"] <= 1.0 for c in out["citations"])


def test_cold_model_loading_does_not_eat_the_llm_deadline(fake, monkeypatch):
    def slow_pipeline():
        time.sleep(1.2)
        return INDEX, CALENDAR

    monkeypatch.setattr(rag, "_pipeline", slow_pipeline)
    monkeypatch.setattr(config, "ANSWER_DEADLINE_S", 1.0)
    monkeypatch.setattr(config, "ANSWER_MIN_LLM_S", 0.1)
    trace = rag.answer_debug("What did the ECB decide?")
    assert trace["result"]["error"] is None and trace["load_s"] >= 1.0


@pytest.mark.parametrize("rerank_seconds, slow_s, passages", [(0.0, 2.0, config.RERANK_N),
                                                              (0.06, 0.03, config.RERANK_N_SLOW)])
def test_warm_up_picks_the_rerank_mode_from_the_timed_rerank(fake, monkeypatch, capsys, rerank_seconds, slow_s,
                                                              passages):
    reranks = []

    def timed_rerank(index, question, hits, top_n, reranker=None):
        reranks.append(top_n)
        time.sleep(rerank_seconds)
        return hits

    monkeypatch.setattr(rag, "hybrid_search", lambda index, q, k, *a, **kw: HITS[:k])
    monkeypatch.setattr(rag, "rerank", timed_rerank)
    monkeypatch.setattr(config, "RERANK_SLOW_S", slow_s)
    out = rag.warm_up()
    assert reranks == [config.RERANK_N, config.RERANK_N]          # one untimed, one timed
    assert out["rerank_mode"]["passages"] == passages
    assert fake["prepared"] == ["answer"] and out["llm"] == "ready"
    assert f"rerank {passages} passages per question" in capsys.readouterr().err
    trace = rag.answer_debug("What did the ECB decide?")
    assert fake["n"] == passages and trace["rerank_mode"]["passages"] == passages
    assert set(rag.answer("What did the ECB decide?")) == {"answer", "refused", "citations", "error"}


def test_warm_up_survives_an_unconfigured_llm_and_says_so(fake, monkeypatch, capsys):
    monkeypatch.setattr(rag, "hybrid_search", lambda index, q, k, *a, **kw: HITS[:k])
    monkeypatch.setattr(rag, "rerank", lambda index, question, hits, top_n, reranker=None: hits)

    def unconfigured(role):
        raise llm.LLMConfigError("ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(llm, "prepare", unconfigured)
    out = rag.warm_up()
    assert out["llm"].startswith("not configured") and "ANTHROPIC_API_KEY" in out["llm"]
    assert "answers will show the passages only" in capsys.readouterr().err


def test_without_warm_up_the_configured_passages_are_used(fake):
    trace = rag.answer_debug("What did the ECB decide?")
    assert fake["n"] == config.RERANK_N and "not called" in trace["rerank_mode"]["reason"]
