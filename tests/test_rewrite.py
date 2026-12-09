"""Tests for rag/rewrite.py (Step B) with a fake LLM and a temporary cache."""
from __future__ import annotations

import time

import pytest

from common import llm
from rag import config, rewrite


@pytest.mark.parametrize("output, query", [
    ('{"query": "ECB longer-term inflation expectations 2025"}', "ECB longer-term inflation expectations 2025"),
    ('Sure: {"query": "Fed labour market"}', "Fed labour market"),
    ('{"query": "inflation"}', None),                      # one word is not a query
    ('{"q": "Fed labour market"}', None),
    ("no json", None),
    (None, None),
])
def test_parse(output, query):
    assert rewrite.parse(output) == query


@pytest.fixture
def fake_llm(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_ANSWER_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("LLM_ANSWER_MODEL", raising=False)
    monkeypatch.setenv("LLM_LOG_PATH", str(tmp_path / "calls.jsonl"))
    monkeypatch.setattr(config, "LLM_CACHE_FILE", tmp_path / "cache.jsonl")
    monkeypatch.setattr(rewrite, "_cache", {})
    state = {"reply": '{"query": "Fed labour market employment 2024"}', "calls": 0}

    def complete(prompt, role, system="", max_tokens=800, **_):
        state["calls"] += 1
        reply = state["reply"]
        if isinstance(reply, Exception):
            raise reply
        return reply() if callable(reply) else reply

    monkeypatch.setattr(llm, "complete", complete)
    return state


def test_rewrite_is_cached(fake_llm):
    assert rewrite.rewrite("How were jobs doing for the Fed in 2024?") == ("Fed labour market employment 2024",
                                                                           "rewritten")
    assert rewrite.rewrite("How were jobs doing for the Fed in 2024?")[0] == "Fed labour market employment 2024"
    assert fake_llm["calls"] == 1


def test_slow_or_failing_rewrite_falls_back_to_the_question(fake_llm):
    fake_llm["reply"] = lambda: time.sleep(1.0) or '{"query": "late reply"}'
    start = time.perf_counter()
    assert rewrite.rewrite("Q one?", timeout=0.2) == (None, "rewrite skipped: not back within 0.2 s")
    assert time.perf_counter() - start < 0.6
    fake_llm["reply"] = llm.LLMError("quota")
    query, note = rewrite.rewrite("Q two?")
    assert query is None and "quota" in note
