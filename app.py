"""Gradio demo: cited answers from Fed and ECB documents, with the tone of each cited sentence.

    python app.py

Needs the prebuilt index (rag/index.faiss, rag/passages.parquet), an LLM key (ANTHROPIC_API_KEY and
LLM_ANSWER_PROVIDER=anthropic, in .env or the Space secrets) and the tone model (CLASSIFIER_MODEL, a Hub id).
"""
from __future__ import annotations

import logging

import gradio as gr
import pysbd

from classifier import predict
from classifier.predict import classify
from rag import corpus
from rag.rag import answer, warm_up

logger = logging.getLogger(__name__)
SEGMENTER = pysbd.Segmenter(language="en", clean=False)
BANK_NAMES = {"fed": "Fed", "ecb": "ECB"}
DOC_NAMES = {"statement": "statement", "minutes": "minutes", "account": "account"}
BADGES = {"hawkish": "🔴 hawkish", "neutral": "⚪ neutral", "dovish": "🟢 dovish"}
EXAMPLES = [
    ["What did the ECB say about financing conditions in its 29 October 2026 monetary policy statement?", "ECB"],
    ["What did the FOMC decide at its 9 December 2026 meeting?", "Fed"],
    ["What did the ECB say about stablecoins in its 29 October 2026 monetary policy statement?", "ECB"],
    ["Will the Fed cut rates next year?", "Fed"],
]


def tone_model() -> str:
    """Name of the tone model, shown in the header so a wrong fallback is visible at once."""
    return predict.model_name()


def tagged_sentences(text: str) -> str:
    """The passage, one sentence per line with its tone. Without a model, the plain passage."""
    sentences = [s.strip() for s in SEGMENTER.segment(text) if s.strip()]
    if not sentences:
        return text
    try:
        tones = classify(sentences)
    except Exception:  # a missing or gated model must not take the answers down
        logger.exception("tone classifier unavailable")
        return f"{text}\n\n*Tone unavailable.*"
    return "\n".join(f"- {BADGES[t['label']]} ({max(t['probs'].values()):.0%}) {s}"
                     for s, t in zip(sentences, tones))


def respond(question: str, bank: str) -> tuple[str, str]:
    question = (question or "").strip()
    if not question:
        return "Please type a question.", ""
    result = answer(question, bank)
    # An internal error with no answer text: never show the visitor an empty box or a stack trace.
    text = result["answer"] or "Something went wrong. Please try again."
    if result["refused"]:
        text = f"**No answer from the documents.** {text}"
    sources = []
    for k, c in enumerate(result["citations"], 1):
        title = (f"### [{k}] {BANK_NAMES.get(c['bank'], c['bank'])} {DOC_NAMES.get(c['doc_type'], c['doc_type'])}, "
                 f"meeting of {c['meeting_date']}, paragraph {c['paragraph']}")
        if c.get("url"):
            title += f" ([source]({c['url']}))"
        sources.append(f"{title}\n\n{tagged_sentences(c['text'])}")
    return text, "\n\n".join(sources)


def coverage() -> str:
    latest = corpus.corpus_coverage(d.meta for d in corpus.load_documents())
    return f"Documents from January 2022 to the meetings of {latest['fed']} (Fed) and {latest['ecb']} (ECB)."


with gr.Blocks(title="Central Bank Communications Assistant") as demo:
    gr.Markdown(
        "# Central Bank Communications Assistant\n"
        "Ask about Federal Reserve and ECB monetary policy. Answers come only from official statements, "
        "minutes and accounts, cite the paragraphs used, and say so when the documents do not contain the "
        f"answer. Each cited sentence is tagged hawkish, neutral or dovish.\n\n{coverage()} "
        f"Questions in English. Tone model: {tone_model()}.")
    with gr.Row():
        question = gr.Textbox(label="Question", max_length=500, scale=4,
                              placeholder="e.g. What did the ECB decide in October 2026?")
        bank = gr.Radio(["All", "Fed", "ECB"], value="All", label="Central bank", scale=1)
    button = gr.Button("Ask", variant="primary")
    gr.Examples(EXAMPLES, inputs=[question, bank])
    gr.Markdown("The first two examples are answered from the documents, with citations. "
                "The last two are refused on purpose: stablecoins are not in that statement, "
                "and the assistant does not make forecasts. Try your own question, including one the documents cannot answer.")
    output = gr.Markdown()
    gr.Markdown("## Sources and tone\nTone describes the wording of the sentence (a model estimate), not a "
                "market forecast. No investment advice.")
    sources = gr.Markdown()
    # One question at a time: two concurrent questions doubled the latency on a 2-vCPU machine.
    gr.on([button.click, question.submit], respond, [question, bank], [output, sources], concurrency_limit=1)

demo.queue()

if __name__ == "__main__":
    warm_up()
    demo.launch()
