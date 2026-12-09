"""LLM tone labelling, shared by the labeller (role "label") and the zero-shot baseline (role "baseline").

The two roles use different providers (enforced by common/llm.py), so the zero-shot baseline is
never the model that produced the training labels. Answers are cached on disk, keyed by role,
provider, model and sentence, so reruns cost nothing and give the same labels.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from classifier.labels import parse_label

CACHE = Path(__file__).resolve().parents[1] / "logs" / "tone_cache.jsonl"

SYSTEM = (
    "You classify the monetary policy stance of one sentence from a central bank publication "
    "(Federal Reserve or European Central Bank). Answer with exactly one word: hawkish, dovish or neutral."
)

GUIDE = """Definitions (from the point of view of the central bank's policy stance):
- hawkish: the sentence supports or signals tighter monetary policy: higher interest rates, less asset
  purchases, concern that inflation is too high or rising, strong growth or a tight labour market
  that could push prices up.
- dovish: the sentence supports or signals looser monetary policy: lower interest rates, more asset
  purchases, concern about weak growth, rising unemployment, or inflation that is too low or falling.
- neutral: neither, or both in balance: purely factual or procedural statements, descriptions without
  a clear policy direction, or sentences unrelated to monetary policy.
Judge the sentence on its own, as written; do not use outside knowledge of what happened later."""


def prompt_for(sentence: str) -> str:
    return f"{GUIDE}\n\nSentence: \"{sentence}\"\n\nStance (one word):"


class ToneLLM:
    """Label sentences with one LLM role, in parallel, with an on-disk cache."""

    def __init__(self, role: str, workers: int = 8, cache: Path = CACHE):
        from dotenv import load_dotenv

        from common.llm import role_settings
        load_dotenv()   # API keys and providers come from .env, as in common/llm.py
        self.role = role
        self.settings = role_settings(role, os.environ)
        self.workers = workers
        self.cache_path = cache
        self.lock = threading.Lock()
        self.cache = {}
        if cache.exists():
            for line in cache.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.cache[record["key"]] = record["answer"]

    def _key(self, sentence: str) -> str:
        raw = f"{self.role}|{self.settings.provider}|{self.settings.model}|{sentence}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def answer(self, sentence: str) -> str:
        from common.llm import LLMError, complete
        key = self._key(sentence)
        if key in self.cache:
            return self.cache[key]
        try:
            text = complete(prompt_for(sentence), role=self.role, system=SYSTEM, max_tokens=10)
        except LLMError as error:
            return f"ERROR: {error}"   # not cached: a rerun retries it
        with self.lock:
            self.cache[key] = text
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "role": self.role, "model": self.settings.model,
                                    "sentence": sentence, "answer": text}) + "\n")
        return text

    def label(self, sentences: list[str]) -> tuple[list[str | None], list[str]]:
        """(labels, raw answers); a label is None when the answer names no single label."""
        with ThreadPoolExecutor(self.workers) as pool:
            raw = list(pool.map(self.answer, sentences))
        return [parse_label(r) for r in raw], raw
