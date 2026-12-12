"""Step B of query understanding: the LLM rewrites the question as a search query.

The rewrite only adds candidates: hybrid search fuses the dense and BM25 rankings of both the question and
its rewrite, and the reranker still scores passages against the user's question. Step A's filters and
refusals stay deterministic. The call gets REWRITE_TIMEOUT_S; if it is not back in time, or the reply is not
a valid query, the question is searched alone. Rewrites are cached (rag/cache/llm_cache.jsonl), so the
evaluation is reproducible and a repeated question costs nothing.
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from common import llm
from rag import config, prompts
from rag.llm_cache import LLMCache, Request

_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rewrite")
_lock = threading.Lock()
_cache: dict[str, LLMCache] = {}


def request(question: str) -> Request:
    return Request(prompts.rewrite_prompt(question), prompts.REWRITE_SYSTEM, config.REWRITE_MAX_TOKENS)


def parse(output: str | None) -> str | None:
    """The query from {"query": "..."}, if it has 2 to 30 words."""
    match = re.search(r"\{.*\}", output or "", re.DOTALL)
    try:
        query = json.loads(match.group(0)).get("query") if match else None
    except (json.JSONDecodeError, AttributeError):
        return None
    return query.strip() if isinstance(query, str) and 2 <= len(query.split()) <= 30 else None


def _llm_cache() -> LLMCache:
    with _lock:
        if "answer" not in _cache:
            _cache["answer"] = LLMCache(config.LLM_CACHE_FILE, "answer", attempts=1)
    return _cache["answer"]


def rewrite(question: str, timeout: float = config.REWRITE_TIMEOUT_S) -> tuple[str | None, str]:
    """(query or None, what happened) -- never raises."""
    try:
        future = _pool.submit(_llm_cache().complete, request(question))
        query = parse(future.result(timeout=timeout))
        return query, "rewritten" if query else "invalid rewrite"
    except FutureTimeout:
        return None, f"rewrite skipped: not back within {timeout} s"
    except llm.LLMError as error:
        return None, f"rewrite failed: {error}"
