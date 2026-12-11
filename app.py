"""Gradio demo of the Central Bank Communications Assistant (part D).

    python app.py          # needs ANTHROPIC_API_KEY and LLM_ANSWER_PROVIDER=anthropic in .env (or Space secrets)

Ask a question about Fed or ECB monetary policy: the RAG (rag.rag.answer) answers from the official documents
with numbered citations, or refuses. Under "Sources and tone", every cited passage is split into sentences and
each sentence gets the hawkish / neutral / dovish tone of the fine-tuned classifier (classifier.predict).
The answer never depends on the classifier: if it fails, the passages are shown without tone.
"""
from __future__ import annotations

import html
import json
import logging
from functools import lru_cache
from pathlib import Path

import gradio as gr

from classifier.predict import classify, model_name
from rag.rag import answer, warm_up

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
BUILD_REPORT = ROOT / "rag" / "build_report.json"
MAX_QUESTION_CHARS = 500
BANKS = ["All", "Fed", "ECB"]
FALLBACK_LINE = "Something went wrong while answering. Please try again, or rephrase the question."
TONE_UNAVAILABLE = "Tone unavailable"
DOC_LABELS = {("fed", "statement"): "Fed statement", ("fed", "minutes"): "Fed minutes",
              ("ecb", "statement"): "ECB monetary policy statement", ("ecb", "account"): "ECB account"}
TONE_COLOURS = {"hawkish": "#b42318", "neutral": "#475467", "dovish": "#175cd3"}
EXAMPLES = [
    ["What did the FOMC decide at its 9 December 2026 meeting?", "Fed"],
    ["How did the Fed's decision in December 2026 differ from October 2026?", "Fed"],
    ["What did the ECB say about financing conditions in its 29 October 2026 monetary policy statement?", "ECB"],
    ["Should I buy Bunds now?", "All"],
]


def coverage_line() -> str:
    """'Documents up to: Fed 9 December 2026, ECB 29 October 2026 · Tone model: <name>'."""
    try:
        from rag.corpus import format_date

        cov = json.loads(BUILD_REPORT.read_text(encoding="utf-8"))["corpus_coverage"]
        docs = ", ".join(f"{label} meeting of {format_date(cov[bank])}" for bank, label in
                         (("fed", "latest Fed"), ("ecb", "latest ECB")) if cov.get(bank))
    except Exception:  # the header must never stop the app
        logger.exception("could not read the corpus coverage")
        docs = "Fed and ECB documents from 2022"
    return f"Coverage: {docs}. Tone model: `{model_name()}`."


@lru_cache(maxsize=1)
def _segmenter():
    import pysbd

    return pysbd.Segmenter(language="en", clean=False)


def sentences(text: str) -> list[str]:
    try:
        parts = [s.strip() for s in _segmenter().segment(text)]
    except Exception:
        logger.exception("sentence splitting failed")
        parts = [text.strip()]
    return [s for s in parts if s]


def source_title(k: int, c: dict) -> str:
    label = DOC_LABELS.get((c.get("bank"), c.get("doc_type")),
                           f"{str(c.get('bank', '')).upper()} {c.get('doc_type', 'document')}")
    title = f"[{k}] {label}, meeting of {c.get('meeting_date', '?')}, paragraph {c.get('paragraph', '?')}"
    url = c.get("url")
    link = f' (<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener">source link</a>)' if url else ""
    return f"<p><strong>{html.escape(title)}</strong>{link}</p>"


def tone_badge(tone: dict | None) -> str:
    if tone is None:
        return ""
    label = tone["label"]
    prob = tone.get("probs", {}).get(label)
    text = f"{label} {prob:.2f}" if isinstance(prob, (int, float)) else label
    colour = TONE_COLOURS.get(label, "#475467")
    return (f'<span style="background:{colour};color:#fff;border-radius:4px;padding:0 6px;'
            f'font-size:0.8em;margin-right:6px;white-space:nowrap">{html.escape(text)}</span>')


def render_sources(citations: list[dict]) -> str:
    """Every citation with its title and link, then its sentences with their tone badges (or without tone when
    the classifier fails)."""
    if not citations:
        return ""
    split = [sentences(str(c.get("text", ""))) for c in citations]
    flat = [s for group in split for s in group]
    tones: list[dict | None]
    note = ""
    try:
        tones = list(classify(flat)) if flat else []
        if len(tones) != len(flat):
            raise ValueError(f"{len(tones)} tones for {len(flat)} sentences")
    except Exception:
        logger.exception("tone classifier failed; showing the passages without tone")
        tones, note = [None] * len(flat), f"<p><em>{TONE_UNAVAILABLE}.</em></p>"
    parts, i = [note], 0
    for k, (c, group) in enumerate(zip(citations, split), 1):
        parts.append(source_title(k, c))
        items = []
        for s in group:
            items.append(f"<li>{tone_badge(tones[i])}{html.escape(s)}</li>")
            i += 1
        parts.append(f'<ul style="list-style:none;padding-left:0">{"".join(items)}</ul>')
    return "".join(parts)


def respond(question: str, bank: str) -> tuple[str, str]:
    """(answer in Markdown, sources and tone in HTML). Never raises: the user never sees a stack trace."""
    try:
        question = (question or "")[:MAX_QUESTION_CHARS]
        res = answer(question, bank if bank in BANKS else "All")
        text = (res.get("answer") or "").strip()
        if res.get("error"):
            logger.warning("answer() error: %s", res["error"])
        if not text:
            return FALLBACK_LINE, ""
        return text, render_sources(res.get("citations") or [])
    except Exception:
        logger.exception("respond() failed")
        return FALLBACK_LINE, ""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Central Bank Communications Assistant") as demo:
        gr.Markdown("# Central Bank Communications Assistant\n"
                    "Answers about Fed and ECB monetary policy from their official statements, minutes and "
                    "accounts, with the paragraphs it used, or a refusal when the answer is not in them. "
                    "No forecasts, no investment advice.")
        gr.Markdown(coverage_line())
        with gr.Row():
            question = gr.Textbox(label="Question", max_length=MAX_QUESTION_CHARS, lines=2, scale=4,
                                  placeholder="What did the ECB decide in October 2026?")
            bank = gr.Radio(BANKS, value="All", label="Central bank", scale=1)
        ask = gr.Button("Ask", variant="primary")
        out_answer = gr.Markdown(label="Answer")
        with gr.Accordion("Sources and tone", open=True):
            out_sources = gr.HTML()
        gr.Examples(EXAMPLES, inputs=[question, bank])
        # one event for both triggers, one question at a time: two concurrent questions doubled latency
        gr.on([ask.click, question.submit], respond, inputs=[question, bank], outputs=[out_answer, out_sources],
              concurrency_limit=1, concurrency_id="answer")
    return demo


demo = build_demo()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("[app] warm_up:", warm_up(), flush=True)
    try:
        classify(["The Committee anticipates that further tightening may be needed."])   # loads the model
    except Exception:
        logger.exception("tone classifier unavailable at start-up; answers will show passages without tone")
    demo.queue(default_concurrency_limit=1).launch()
