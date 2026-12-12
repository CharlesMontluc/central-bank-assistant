"""Disk cache for offline LLM calls (dev-set generation, relevance judgments): each prompt is paid for once.

The cache is a JSONL file kept in the repo (project rule: save every expensive API result). The key covers
the model, system prompt, prompt and max_tokens, so changing any of them makes a new call, and re-running a
script after a crash only pays for what is missing. Claude has no temperature 0 (see common/llm.py), so the
cache is also what makes the dev set reproducible.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from common import llm


class Request(NamedTuple):
    prompt: str
    system: str = ""
    max_tokens: int = 300


class LLMCache:
    def __init__(self, path: Path, role: str, attempts: int = 3):
        self.path, self.role, self.attempts = path, role, attempts
        self.model = llm.role_settings(role, os.environ).model
        self._lock = threading.Lock()
        self._entries: dict[str, str] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        entry = json.loads(line)
                        self._entries[entry["key"]] = entry["output"]

    def key(self, request: Request) -> str:
        payload = json.dumps([self.model, request.system, request.prompt, request.max_tokens])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def cached(self, request: Request) -> str | None:
        return self._entries.get(self.key(request))

    def complete(self, request: Request) -> str:
        """Cached output, or a new call (retried with backoff); raises llm.LLMError after the last attempt."""
        key = self.key(request)
        if key in self._entries:
            return self._entries[key]
        for attempt in range(self.attempts):
            try:
                output = llm.complete(request.prompt, self.role, request.system, request.max_tokens)
                break
            except llm.LLMError:
                if attempt == self.attempts - 1:
                    raise
                time.sleep(2 ** (attempt + 1))
        with self._lock:
            self._entries[key] = output
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": self.model, "output": output}, ensure_ascii=False) + "\n")
        return output

    def complete_many(self, requests: list[Request], workers: int) -> list[str | None]:
        """Outputs in order; None where every attempt failed (the next run retries them)."""
        def one(request: Request) -> str | None:
            try:
                return self.complete(request)
            except llm.LLMError:
                return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, requests))


def logged_cost(since: datetime, role: str) -> dict:
    """Calls, tokens and USD cost of the calls logged by common.llm since `since` for one role."""
    path = Path(os.environ.get("LLM_LOG_PATH") or llm.DEFAULT_LOG_PATH)
    totals = {"calls": 0, "failed_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    if not path.exists():
        return totals
    with path.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["role"] != role or datetime.fromisoformat(record["ts"]) < since:
                continue
            totals["calls"] += 1
            totals["failed_calls"] += record.get("error") is not None
            totals["input_tokens"] += record.get("input_tokens") or 0
            totals["output_tokens"] += record.get("output_tokens") or 0
            totals["cost_usd"] += record.get("cost_usd") or 0.0
    totals["cost_usd"] = round(totals["cost_usd"], 4)
    return totals
