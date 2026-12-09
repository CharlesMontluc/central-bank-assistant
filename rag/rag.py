"""answer(question, bank="All") -> dict: the RAG of Part B (passation 4 and 5.2). Never raises.

    from rag.rag import answer, warm_up
    warm_up()                                    # once at app start: loads the index and models, runs one query
    result = answer("What did the ECB decide in October 2026?", bank="ECB")
    python -m rag.rag "What did the ECB decide in October 2026?" --bank ECB      # same, from the shell

Pipeline: Step A filters and refusals (query.py) -> [Step B LLM rewrite if USE_REWRITE (rewrite.py), skipped
past REWRITE_TIMEOUT_S] -> hybrid search inside the filters (dense + BM25, RRF)
-> cross-encoder reranking of RERANK_N passages, RERANK_N_SLOW on a slow machine (for a comparison, of each
compared meeting separately, so both reach the top 5) -> confidence gate on the best reranker score (refuse without calling the LLM) -> LLM
answer from the 5 best passages, citing [1]..[5] -> citation clean-up. One deadline of ANSWER_DEADLINE_S
per call, counted once the models are loaded (call warm_up() at start-up so no user waits for them): if the
LLM fails or is too slow, `error` is set and the 5 passages are still returned.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import asdict

from common import llm
from rag import config, prompts
from rag.corpus import DOC_TYPE_NAMES
from rag.query import Calendar, QueryPlan, understand
from rag.retrieve import Hit, SearchIndex, hybrid_search, load_index, rerank

NOT_FOUND = "I could not find the answer in the Fed and ECB documents I have."
EMPTY_QUESTION = "Please ask a question about Federal Reserve or ECB monetary policy."
LLM_FAILED = "The language model is unavailable right now. Here are the most relevant passages from the documents."
BANKS = ("all", "fed", "ecb")
CITATION_LIST = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")
CITATION = re.compile(r"\[(\d+)\]")

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_state: dict[str, object] = {}
_llm_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="answer-llm")


def _pipeline() -> tuple[SearchIndex, Calendar]:
    """Index, models and meeting calendar, loaded once per process (thread-safe)."""
    with _lock:
        if "index" not in _state:
            index = load_index(with_reranker=True)
            _state.update(index=index, calendar=Calendar.from_passages(index.passages))
    return _state["index"], _state["calendar"]


WARM_UP_QUESTION = "What did the ECB decide at its latest meeting?"


def warm_up() -> dict:
    """Load everything and run the first searches, so no user pays for them, then choose the rerank mode.

    The second rerank of RERANK_N passages is timed (the first one includes one-off initialisation): above
    RERANK_SLOW_S the machine is too slow for the 9 s budget and the whole process reranks RERANK_N_SLOW
    passages instead. The choice is printed to stderr (the Space log), returned, and shown in answer_debug().
    """
    start = time.perf_counter()
    index, _ = _pipeline()
    loaded = time.perf_counter()
    hits = hybrid_search(index, WARM_UP_QUESTION, config.RERANK_N)
    rerank(index, WARM_UP_QUESTION, hits, config.RERANK_N)
    timed = time.perf_counter()
    rerank(index, WARM_UP_QUESTION, hits, config.RERANK_N)
    seconds = time.perf_counter() - timed
    slow = seconds > config.RERANK_SLOW_S
    mode = {"passages": config.RERANK_N_SLOW if slow else config.RERANK_N, "warm_up_rerank_s": round(seconds, 3),
            "reason": f"rerank of {config.RERANK_N} took {seconds:.2f} s "
                      f"({'>' if slow else '<='} {config.RERANK_SLOW_S} s)"}
    _state["rerank_mode"] = mode
    print(f"[rag] warm_up: rerank {mode['passages']} passages per question; {mode['reason']}", file=sys.stderr,
          flush=True)
    try:
        llm.prepare("answer")            # the SDK import (~0.5 s) is not spent from the first question's deadline
        llm_status = "ready"
    except llm.LLMError as error:
        llm_status = f"not configured: {error}"
        print(f"[rag] warm_up: answer LLM {llm_status}; answers will show the passages only", file=sys.stderr,
              flush=True)
    return {"load_s": round(loaded - start, 2), "first_search_s": round(timed - loaded, 2), "rerank_mode": mode,
            "llm": llm_status}


def rerank_mode() -> dict:
    """The mode chosen by warm_up(), or the configured default when warm_up() was not called."""
    return _state.get("rerank_mode", {"passages": config.RERANK_N, "warm_up_rerank_s": None,
                                      "reason": "warm_up() not called: configured default"})


def retrieve(index: SearchIndex, question: str, plan: QueryPlan, extra_queries: tuple[str, ...] = (),
             reranker=None, n: int | None = None, use_reranker: bool = True) -> list[Hit]:
    """Candidates from the question and its rewrite (if any), reranked against the question: n passages
    (RERANK_N) by `reranker` (index.reranker); a comparison reranks n // groups per compared meeting.
    use_reranker=False keeps the fused order (evaluation of the no-reranker option)."""
    p = index.passages
    in_banks = p["bank"].isin(plan.banks).to_numpy()
    n = n or config.RERANK_N

    def ranked(mask, k: int) -> list[Hit]:
        hits = hybrid_search(index, question, k, mask, extra_queries)
        return rerank(index, question, hits, k, reranker) if use_reranker else hits

    if not plan.groups:
        return ranked(in_banks, n)
    k = max(config.ANSWER_TOP_K, n // len(plan.groups))
    groups = [ranked(in_banks & p["meeting_date"].isin(dates).to_numpy() & p["is_meeting"].to_numpy(), k)
              for dates in plan.groups]
    return groups[0] if len(groups) == 1 else merge_groups(groups, config.ANSWER_TOP_K)


def merge_groups(groups: list[list[Hit]], k: int) -> list[Hit]:
    """Comparison: the best k // len(groups) passages of every compared meeting first, then the rest by score."""
    quota = max(1, k // len(groups))
    head = sorted((h for g in groups for h in g[:quota]), key=lambda h: (-h.score, h.row))
    rest = sorted((h for g in groups for h in g[quota:]), key=lambda h: (-h.score, h.row))
    return head + rest


def citation(index: SearchIndex, hit: Hit) -> dict:
    p = index.passages.iloc[hit.row]
    return {"doc_id": p["doc_id"], "bank": p["bank"], "doc_type": p["doc_type"], "meeting_date": p["meeting_date"],
            "paragraph": int(p["paragraph"]), "text": p["text"], "url": p["url"], "score": round(hit.score, 4)}


def clean_citations(text: str, n: int) -> str:
    """[1, 2] -> [1][2]; references to passages that do not exist are removed."""
    text = CITATION_LIST.sub(lambda m: "".join(f"[{x.strip()}]" for x in m.group(1).split(",")), text)
    return CITATION.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n else "", text).strip()


def result(answer: str = "", refused: bool = False, citations: list[dict] | None = None,
           error: str | None = None) -> dict:
    return {"answer": answer, "refused": refused, "citations": citations or [], "error": error}


def ask_llm(question: str, citations: list[dict], seconds: float) -> tuple[str | None, str | None]:
    """(text, error): the time left is the call's whole budget, retries included (llm.complete), so a hanging
    API stops with the deadline; the call runs in a worker so the wait is capped at `seconds` regardless."""
    passages = [c | {"doc_label": DOC_TYPE_NAMES[(c["bank"], c["doc_type"])]} for c in citations]
    future = _llm_pool.submit(llm.complete, prompts.answer_prompt(question, passages), "answer",
                              prompts.ANSWER_SYSTEM, config.ANSWER_MAX_TOKENS, budget_s=seconds)
    try:
        return future.result(timeout=seconds), None
    except FutureTimeout:
        return None, f"the language model did not answer within {seconds:.1f} s"
    except llm.LLMError as error:
        return None, f"the language model failed: {error}"


def answer_debug(question: str, bank: str = "All", use_llm: bool = True) -> dict:
    """answer() plus a trace (plan, retrieved passages, gate, timings). use_llm=False stops before the LLM."""
    start = time.perf_counter()
    trace: dict = {"question": question, "bank": bank, "prompt_version": prompts.ANSWER_PROMPT_VERSION}

    def done(res: dict) -> dict:
        trace["result"], trace["seconds"] = res, round(time.perf_counter() - start, 3)
        return trace

    if not isinstance(question, str) or not question.strip():
        return done(result(EMPTY_QUESTION, refused=True))
    if str(bank).strip().lower() not in BANKS:
        return done(result(error=f"unknown bank filter {bank!r}: use All, Fed or ECB"))
    loading = time.perf_counter()
    index, calendar = _pipeline()
    if time.perf_counter() - loading > 0.5:       # cold models (warm_up() was not called): not the LLM's budget
        trace["load_s"] = round(time.perf_counter() - loading, 2)
    deadline_start = time.perf_counter()
    plan = understand(question, str(bank).strip(), calendar)
    trace["plan"] = asdict(plan)
    if plan.refusal:
        return done(result(plan.refusal, refused=True))
    extra: tuple[str, ...] = ()
    if config.USE_REWRITE:
        from rag.rewrite import rewrite

        query, note = rewrite(question, min(config.REWRITE_TIMEOUT_S, config.ANSWER_DEADLINE_S / 4))
        trace["rewrite"] = {"query": query, "note": note}
        extra = (query,) if query else ()
    mode = rerank_mode()
    trace["rerank_mode"] = mode
    hits = retrieve(index, question, plan, extra, n=mode["passages"])
    trace["retrieved"] = [(index.passages.at[h.row, "passage_id"], round(h.score, 4)) for h in hits[:10]]
    best = hits[0].score if hits else 0.0
    trace["gate"] = {"best_score": round(best, 4), "threshold": config.GATE_THRESHOLD}
    if best < config.GATE_THRESHOLD:
        return done(result(NOT_FOUND, refused=True))
    citations = [citation(index, h) for h in hits[:config.ANSWER_TOP_K]]
    if not use_llm:
        return done(result(citations=citations))
    left = config.ANSWER_DEADLINE_S - (time.perf_counter() - deadline_start)
    if left < config.ANSWER_MIN_LLM_S:
        return done(result(LLM_FAILED, citations=citations, error="deadline reached before the LLM call"))
    text, error = ask_llm(question, citations, left)
    if error:
        return done(result(LLM_FAILED, citations=citations, error=error))
    if prompts.NOT_IN_DOCUMENTS in text:
        return done(result(NOT_FOUND, refused=True))
    return done(result(clean_citations(text, len(citations)), citations=citations))


def answer(question: str, bank: str = "All") -> dict:
    """bank in {"All", "Fed", "ECB"}. Returns {"answer": str, "refused": bool, "citations": [{"doc_id", "bank",
    "doc_type", "meeting_date", "paragraph", "text", "url", "score"}], "error": str | None}.
    [k] in the answer is citations[k-1]. Never raises."""
    try:
        return answer_debug(question, bank)["result"]
    except Exception as error:  # the demo must never show a Python error
        logger.exception("answer() failed")
        return result(error=f"internal error: {type(error).__name__}: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the RAG one question.")
    parser.add_argument("question")
    parser.add_argument("--bank", default="All", choices=["All", "Fed", "ECB"])
    parser.add_argument("--debug", action="store_true", help="print the trace (plan, passages, gate, timings)")
    args = parser.parse_args()
    out = answer_debug(args.question, args.bank) if args.debug else answer(args.question, args.bank)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
