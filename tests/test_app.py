"""Tests for app.py with the RAG and the classifier replaced by stubs: no network, no model download."""
from __future__ import annotations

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
    assert "### [1] Fed minutes, meeting of 2026-10-28, paragraph 12" in sources
    assert "([source](https://www.federalreserve.gov/monetarypolicy/fomcminutes20261028.htm))" in sources
    assert "### [2] ECB statement, meeting of 2026-10-29, paragraph 3" in sources
    assert "- 🔴 hawkish (80%) Inflation remained elevated." in sources
    assert "- ⚪ neutral (80%) Participants saw risks to employment as balanced." in sources
    assert "Tone unavailable" not in sources


def test_classifier_failure_shows_tone_unavailable_and_keeps_the_answer(monkeypatch):
    def broken(sentences):
        raise OSError("model not found")

    monkeypatch.setattr(app, "answer", fake_answer())
    monkeypatch.setattr(app, "classify", broken)
    text, sources = app.respond("What did the Fed say about inflation?", "Fed")
    assert text == "The Fed held rates [1]."
    assert sources.count("*Tone unavailable.*") == 2
    assert "### [1] Fed minutes" in sources and "Inflation remained elevated." in sources
    assert "80%" not in sources


def test_error_with_an_empty_answer_gives_the_fallback_line(monkeypatch):
    monkeypatch.setattr(app, "answer", fake_answer(text="", citations=[], error="internal error: KeyError: 'x'"))
    monkeypatch.setattr(app, "classify", fake_classify)
    text, sources = app.respond("anything", "All")
    assert text == "Something went wrong. Please try again." and sources == ""
    assert "KeyError" not in text


def test_refusal_is_marked_and_has_no_sources(monkeypatch):
    monkeypatch.setattr(app, "answer", fake_answer(text="I do not make forecasts.", citations=[], refused=True))
    monkeypatch.setattr(app, "classify", fake_classify)
    text, sources = app.respond("Will the Fed cut rates next year?", "Fed")
    assert text == "**No answer from the documents.** I do not make forecasts." and sources == ""


def test_empty_question_does_not_call_the_rag(monkeypatch):
    def fail(question, bank):
        raise AssertionError("answer() should not be called")

    monkeypatch.setattr(app, "answer", fail)
    assert app.respond("   ", "All") == ("Please type a question.", "")


def test_header_names_the_coverage_and_the_tone_model(monkeypatch):
    assert "(Fed)" in app.coverage() and "(ECB)" in app.coverage()
    monkeypatch.setenv("CLASSIFIER_MODEL", "org/tone-model")
    assert app.tone_model() == "org/tone-model"
