"""Tests for app.py with the RAG and the classifier replaced by stubs: no network, no model download."""
from __future__ import annotations

import pytest

import app

CITATIONS = [
    {"doc_id": "fed_minutes_20261028", "bank": "fed", "doc_type": "minutes", "meeting_date": "2026-10-28",
     "paragraph": 12, "text": "Inflation remained elevated. Participants saw risks to employment as balanced.",
     "url": "https://www.federalreserve.gov/monetarypolicy/fomcminutes20261028.htm", "score": 0.91},
    {"doc_id": "ecb_statement_20261029", "bank": "ecb", "doc_type": "statement", "meeting_date": "2026-10-29",
     "paragraph": 3, "text": "The Governing Council decided to keep the three key interest rates unchanged.",
     "url": "https://www.ecb.europa.eu/press/press_conference/x.html", "score": 0.85},
]


def fake_answer(text="The Fed held rates [1].", citations=CITATIONS, error=None, refused=False):
    return lambda question, bank: {"answer": text, "refused": refused, "citations": citations, "error": error}


def fake_classify(sentences):
    labels = ["hawkish", "neutral", "dovish"]
    out = []
    for i, _ in enumerate(sentences):
        label = labels[i % 3]
        out.append({"label": label, "probs": {k: (0.8 if k == label else 0.1) for k in labels}})
    return out


def test_citations_render_with_their_titles_links_and_tone_badges(monkeypatch):
    monkeypatch.setattr(app, "answer", fake_answer())
    monkeypatch.setattr(app, "classify", fake_classify)
    text, sources = app.respond("What did the Fed say about inflation?", "Fed")
    assert text == "The Fed held rates [1]."
    assert "[1] Fed minutes, meeting of 2026-10-28, paragraph 12" in sources
    assert "[2] ECB monetary policy statement, meeting of 2026-10-29, paragraph 3" in sources
    assert 'href="https://www.federalreserve.gov/monetarypolicy/fomcminutes20261028.htm"' in sources
    assert sources.count("<li>") == 3                     # 2 + 1 sentences, split with pysbd
    assert "hawkish 0.80" in sources and "neutral 0.80" in sources and "dovish 0.80" in sources
    assert app.TONE_UNAVAILABLE not in sources


def test_classifier_failure_shows_tone_unavailable_and_keeps_the_answer(monkeypatch):
    def broken(sentences):
        raise OSError("model not found")

    monkeypatch.setattr(app, "answer", fake_answer())
    monkeypatch.setattr(app, "classify", broken)
    text, sources = app.respond("What did the Fed say about inflation?", "Fed")
    assert text == "The Fed held rates [1]."
    assert app.TONE_UNAVAILABLE in sources
    assert "[1] Fed minutes" in sources and "Inflation remained elevated." in sources
    assert "0.80" not in sources


def test_error_with_an_empty_answer_gives_the_fallback_line(monkeypatch):
    monkeypatch.setattr(app, "answer", fake_answer(text="", citations=[], error="internal error: KeyError: 'x'"))
    monkeypatch.setattr(app, "classify", fake_classify)
    text, sources = app.respond("anything", "All")
    assert text == app.FALLBACK_LINE and sources == ""
    assert "KeyError" not in text


def test_llm_failure_keeps_its_message_and_the_passages(monkeypatch):
    monkeypatch.setattr(app, "answer", fake_answer(text="The language model is unavailable right now.",
                                                   error="the language model failed: timeout"))
    monkeypatch.setattr(app, "classify", fake_classify)
    text, sources = app.respond("anything", "All")
    assert text.startswith("The language model is unavailable") and "[1] Fed minutes" in sources


def test_refusal_has_no_sources(monkeypatch):
    monkeypatch.setattr(app, "answer", fake_answer(text="I do not make forecasts.", citations=[], refused=True))
    monkeypatch.setattr(app, "classify", fake_classify)
    assert app.respond("Will the Fed cut rates next year?", "Fed") == ("I do not make forecasts.", "")


def test_an_exception_in_answer_never_reaches_the_user(monkeypatch):
    def crash(question, bank):
        raise RuntimeError("boom")

    monkeypatch.setattr(app, "answer", crash)
    assert app.respond("anything", "All") == (app.FALLBACK_LINE, "")


@pytest.mark.parametrize("bank, expected", [("ECB", "ECB"), ("nonsense", "All")])
def test_question_is_capped_and_bank_checked(monkeypatch, bank, expected):
    seen = {}

    def record(question, b):
        seen.update(question=question, bank=b)
        return {"answer": "ok", "refused": False, "citations": [], "error": None}

    monkeypatch.setattr(app, "answer", record)
    app.respond("x" * 2000, bank)
    assert len(seen["question"]) == app.MAX_QUESTION_CHARS and seen["bank"] == expected


def test_passage_text_is_escaped(monkeypatch):
    evil = [CITATIONS[0] | {"text": "<script>alert(1)</script> Rates rose."}]
    monkeypatch.setattr(app, "answer", fake_answer(citations=evil))
    monkeypatch.setattr(app, "classify", fake_classify)
    _, sources = app.respond("q", "All")
    assert "<script>" not in sources and "&lt;script&gt;" in sources


def test_header_names_the_coverage_and_the_tone_model(monkeypatch):
    monkeypatch.setattr(app, "model_name", lambda: "org/tone-model")
    line = app.coverage_line()
    assert "latest Fed meeting of" in line and "latest ECB meeting of" in line and "org/tone-model" in line
