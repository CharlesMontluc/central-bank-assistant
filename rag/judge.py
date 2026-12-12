"""Pooled relevance judgments: which passages answer a dev question.

Pool = dense top-POOL_K and BM25 top-POOL_K over the whole corpus, plus dense and BM25 top-POOL_MEETING_K
within the source meeting(s) (what a date-filtered retriever will see), plus the source passages. The
offline LLM grades every (question, passage) pair 0 / 1 / 2 with prompts.JUDGE. Passages outside the pool
count as not relevant; the evaluation reports how many retrieved passages were never judged, and judges
them with the same cached prompt.
"""
from __future__ import annotations

from rag import config, prompts
from rag.llm_cache import LLMCache, Request
from rag.retrieve import SearchIndex, bm25_search, dense_search, meeting_mask

JUDGE_MAX_TOKENS = 5


def build_pool(index: SearchIndex, question: str, bank: str, meetings: list[str],
               source_rows: tuple[int, ...] = ()) -> list[tuple[int, int]]:
    """(row, best rank over the retrievers) of every pooled passage, best first; sources have rank 0."""
    ranked = [dense_search(index, question, config.POOL_K), bm25_search(index, question, config.POOL_K)]
    if meetings and bank in ("fed", "ecb"):
        mask = meeting_mask(index, bank, meetings)
        ranked += [dense_search(index, question, config.POOL_MEETING_K, mask),
                   bm25_search(index, question, config.POOL_MEETING_K, mask)]
    best = {row: 0 for row in source_rows}
    for hits in ranked:
        for rank, hit in enumerate(hits, 1):
            best[hit.row] = min(best.get(hit.row, rank), rank)
    return sorted(best.items(), key=lambda item: (item[1], item[0]))


def judge_request(index: SearchIndex, question: str, row: int) -> Request:
    passage = index.passages.iloc[row]
    return Request(prompts.judge_prompt(question, passage["title"], passage["text"]), prompts.JUDGE_SYSTEM,
                   JUDGE_MAX_TOKENS)


def parse_grade(output: str | None) -> int | None:
    """0, 1 or 2 from the judge's reply; None when the reply is not a grade."""
    text = (output or "").strip()
    return int(text[0]) if text[:1] in ("0", "1", "2") else None


def judge_pairs(cache: LLMCache, index: SearchIndex, pairs: list[tuple[str, int]]) -> list[int | None]:
    """Grades of (question, row) pairs, all sent concurrently; None where the call or the reply failed."""
    outputs = cache.complete_many([judge_request(index, question, row) for question, row in pairs],
                                  config.LLM_WORKERS)
    return [parse_grade(output) for output in outputs]
