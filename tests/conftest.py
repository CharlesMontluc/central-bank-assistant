"""Shared pytest setup: tests marked `network` are skipped when the Hugging Face Hub cannot be reached.

They download the embedding model or the reranker. Offline, or with HF_HUB_OFFLINE=1, they are skipped instead
of failing; `pytest -m "not network"` leaves them out altogether.
"""
from __future__ import annotations

import functools
import os

import pytest

PROBE_MODEL = "BAAI/bge-small-en-v1.5"      # rag.config.EMBED_MODEL, the first model these tests download


@functools.lru_cache(maxsize=1)
def hub_unreachable() -> str | None:
    """Why the Hub cannot be used (a skip reason), or None when it answers within a few seconds."""
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        return "HF_HUB_OFFLINE is set"
    try:
        from huggingface_hub import HfApi

        HfApi().model_info(PROBE_MODEL, timeout=5)
    except Exception as error:  # no network, proxy refusal, DNS failure, timeout...
        return f"Hugging Face Hub not reachable ({type(error).__name__})"
    return None


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("network") and (reason := hub_unreachable()):
        pytest.skip(f"needs the Hugging Face Hub: {reason}")
