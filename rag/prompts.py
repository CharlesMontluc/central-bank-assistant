"""Prompts of Part B, versioned: every output that depends on a prompt records its version.

Dev-set prompts (generation and relevance judging) are here; the answer, rewrite and no-RAG baseline
prompts are added in P6-P8.
"""
from __future__ import annotations

DEV_PROMPT_VERSION = "dev-v1"
JUDGE_PROMPT_VERSION = "judge-v1"

DEV_SYSTEM = ("You write evaluation questions for an assistant that answers questions from Federal Reserve "
              "documents (FOMC statements and minutes) and European Central Bank documents (monetary policy "
              "statements and accounts) from 2022 to 2026. Write in English. Reply with one JSON object and "
              "nothing else.")

QUESTION_TYPES = {
    "fact": "asks about one specific point the passage makes (a decision, an assessment, a reason or a risk). "
            "Refer to the time by year only, for example 'in 2024'.",
    "number": "asks for a number, rate or percentage stated in the passage. Name the meeting by month and year.",
    "vague": "is phrased the way a member of the public would ask: plain words, no technical terms, no figures, "
             "and a loose time reference such as 'early 2023' or 'mid-2024'.",
    "dated": "asks what the bank said or decided about a topic at one meeting, named by month and year, for "
             "example 'at the June 2024 meeting'.",
}

_STYLE = """- Name the bank: "the Fed", "the FOMC", "the ECB" or "the Governing Council".
- Paraphrase: never copy more than three consecutive words from the passage.
- Never refer to "the passage", "the text", "the document" or "the minutes" as something the reader sees."""

SINGLE = """Document: {title}
Passage:
\"\"\"{text}\"\"\"

Write one question that this passage answers. The question {instruction}

Rules:
- Someone searching all the documents must be able to answer it from this passage alone.
{style}
- At most 30 words.

Reply with JSON: {{"question": "...", "answer": "the answer from the passage, at most 25 words"}}"""

COMPARISON = """Two passages from {bank} documents of two different meetings.

Passage A, {title_a}:
\"\"\"{text_a}\"\"\"

Passage B, {title_b}:
\"\"\"{text_b}\"\"\"

Write one question asking how what the bank said on their common topic changed, or stayed the same, between
the two meetings. Name both meetings by month and year. Answering must need both passages.
{style}
- At most 35 words.

If the two passages share no topic, reply {{"question": null}}.
Otherwise reply with JSON: {{"question": "...", "answer": "what A says, what B says, what changed; at most 40 words"}}"""

UNANSWERABLE = {
    "other_bank": "Write a question a user might ask about what the {other_bank} said or decided about {topic} "
                  "in {year}. It must be about the {other_bank}, not the Fed or the ECB.",
    "forecast": "Write a question asking for a prediction: what {bank_name} will do, or what will happen, about "
                "{topic} in the future (for example at its next meeting or in 2027). It must ask what will "
                "happen, not what the bank has said.",
    "advice": "Write a question asking for personal financial advice about {asset}, based on {bank_name}'s "
              "recent policy. It must ask what the user should do.",
    "after_corpus": "Write a question about what {bank_name} decided or said about {topic} at its {month} "
                    "meeting.",
    "no_meeting": "Write a question about what {bank_name} decided or said about {topic} at its {month} "
                  "meeting.",
    "absent_detail": "Here is a passage from the {title}:\n\"\"\"{text}\"\"\"\n\nWrite a question about the same "
                     "topic and the same meeting ({month}) that asks for a specific detail this passage does "
                     "NOT give and that such a document would be unlikely to contain: for example an exact "
                     "figure it does not state, who argued for what, or a breakdown by country or sector.",
}

UNANSWERABLE_TAIL = """
Rules:
- Natural wording, at most 30 words.
- Never refer to "the passage" or "the document".

Reply with JSON: {"question": "..."}"""

JUDGE_SYSTEM = ("You judge how relevant a passage from a Federal Reserve or European Central Bank monetary "
                "policy document is to a user's question. Reply with a single digit.")

JUDGE = """Question: {question}

Passage from the {title}:
\"\"\"{text}\"\"\"

Grade the passage:
2 = it contains the answer, or the information for one part of the answer (for example one of two meetings
    being compared). When the question names a meeting, a month or a year, the passage must come from it.
1 = it is on the topic of the question but does not answer it.
0 = it is not about the question's topic.

Reply with 0, 1 or 2 only."""


def single_prompt(title: str, text: str, qtype: str) -> str:
    return SINGLE.format(title=title, text=text, instruction=QUESTION_TYPES[qtype], style=_STYLE)


def comparison_prompt(bank: str, title_a: str, text_a: str, title_b: str, text_b: str) -> str:
    return COMPARISON.format(bank=bank, title_a=title_a, text_a=text_a, title_b=title_b, text_b=text_b,
                             style=_STYLE)


def unanswerable_prompt(trap: str, **params: str) -> str:
    return UNANSWERABLE[trap].format(**params) + UNANSWERABLE_TAIL


def judge_prompt(question: str, title: str, text: str) -> str:
    return JUDGE.format(question=question, title=title, text=text)


# --------------------------------------------------------------------------- answer (rag/rag.py)

ANSWER_PROMPT_VERSION = "answer-v1"
NOT_IN_DOCUMENTS = "NOT_IN_DOCUMENTS"

# The passation's starting prompt (5.2), plus the length limit and how to answer a comparison.
ANSWER_SYSTEM = f"""You answer questions about Federal Reserve and ECB monetary policy communications.
Use ONLY the numbered passages below. Cite every claim with its passage number, e.g. [2].
If the passages do not contain the answer, reply exactly: {NOT_IN_DOCUMENTS}
Do not forecast, give investment advice, or use outside knowledge.
When the question compares meetings, say what each meeting said, then what changed.
Answer in English, in at most 120 words."""


def answer_prompt(question: str, passages: list[dict]) -> str:
    """passages: citation dicts in order; [k] is passages[k-1]."""
    lines = [f"[{k}] ({p['bank'].upper() if p['bank'] == 'ecb' else 'Fed'}, {p['doc_label']}, meeting "
             f"{p['meeting_date']}, para {p['paragraph']}) {p['text']}" for k, p in enumerate(passages, 1)]
    return "Passages:\n" + "\n".join(lines) + f"\n\nQuestion: {question}"


# --------------------------------------------------------------------------- no-RAG baseline (rag/eval_rag.py)

BASELINE_PROMPT_VERSION = "baseline-v1"
# Same model, same length rule, no passages: shows what retrieval adds and what the LLM invents without it.
BASELINE_SYSTEM = """You answer questions about Federal Reserve and ECB monetary policy communications.
Answer in English, in at most 120 words."""


def baseline_prompt(question: str, bank: str) -> str:
    return question if bank == "All" else f"(About the {bank}.) {question}"


# --------------------------------------------------------------------------- query rewrite (rag/rewrite.py, Step B)

REWRITE_PROMPT_VERSION = "rewrite-v1"
REWRITE_SYSTEM = ("You turn user questions into search queries for a search engine over Federal Reserve documents "
                  "(FOMC statements and minutes) and ECB documents (monetary policy statements and accounts). "
                  "Reply with one JSON object and nothing else.")

# The examples are generic on purpose: none comes from the dev or test questions.
REWRITE = """Question: {question}

Write a search query of 5 to 15 words in the vocabulary of these documents. Replace everyday words with the
terms central banks use (for example "jobs" -> "labour market employment", "prices going up" -> "inflation",
"printing money" -> "asset purchases"), keep the bank, the dates and the figures, and drop filler words.

Reply with JSON: {{"query": "..."}}"""


def rewrite_prompt(question: str) -> str:
    return REWRITE.format(question=question)
