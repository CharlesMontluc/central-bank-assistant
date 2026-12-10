"""One entry point for every LLM call in the project.

Each role gets its provider from .env, so switching provider never touches code:

    LLM_ANSWER_PROVIDER=anthropic      # anthropic | groq | gemini  (RAG answers, part B)
    LLM_LABEL_PROVIDER=anthropic       # labels the training sentences (part C)
    LLM_BASELINE_PROVIDER=gemini       # zero-shot baseline (part C): must differ from LLM_LABEL_PROVIDER
    LLM_ANSWER_MODEL=...               # optional, overrides DEFAULT_MODELS (same for LABEL / BASELINE)
    ANTHROPIC_API_KEY=...  GROQ_API_KEY=...  GEMINI_API_KEY=...

The module refuses to load when LLM_LABEL_PROVIDER == LLM_BASELINE_PROVIDER: the baseline would be
scored by the model that produced the training labels. A role whose provider is unset only fails
when it is called, so the Space can run with the answer role alone.

Every call is appended to logs/llm_calls.jsonl (LLM_LOG_PATH overrides): prompt, output, model,
tokens, latency and cost. API keys are never logged. LLM_LOG_DISABLED=1 turns the log off (the Space:
the file would grow with every question).

Usage:
    from common.llm import complete, LLMError
    text = complete("...", role="answer", system="You answer ...")
    text = complete("...", role="answer", budget_s=6.5)   # a caller with a deadline: retries included
    python -m common.llm --check       # one tiny call per configured role
"""
from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROLES = ("answer", "label", "baseline")
DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-3.5-flash-lite",
}
KEY_VARS = {"anthropic": "ANTHROPIC_API_KEY", "groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}

# Anthropic calls never send temperature / top_p / top_k: Claude Haiku 5.5 rejects temperature 0, and
# the API version of anthropic 2.x (2026-10-21) rejects the field for every model, Haiku 4.5 included
# (live check, 9 Dec 2026). Reproducibility comes from caching results on disk. Groq and Gemini use 0.
TEMPERATURE = 0.0
# Extra request fields per Claude model. Haiku 5.5 thinks by default, even at effort low; turning
# thinking off halved the output tokens and cut latency by about a third on a reasoning prompt
# (live check, 9 Dec 2026). Disabled thinking is accepted up to effort high. Claude Haiku 4.5
# rejects `effort` with a 400, hence per model.
ANTHROPIC_OPTIONS = {"claude-haiku-5-5": {"output_config": {"effort": "low"}, "thinking": {"type": "disabled"}}}
# USD per million tokens (input, output), from platform.claude.com/docs/en/about-claude/pricing
# on 2026-12-09. Haiku 5.5 costs more above 100k prompt tokens; our prompts stay far below.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-haiku-4-5": (1.00, 5.00)}

# Without a budget, the timeout applies to each HTTP attempt and the Anthropic and Groq SDKs retry
# MAX_RETRIES times on network errors, 408/409/429 and 5xx (google-genai does not retry unless asked):
# a hanging call can take 2 x 15 s. Callers with a deadline pass budget_s instead (see complete()).
DEFAULT_TIMEOUT_S = 15.0
MAX_RETRIES = 1
RETRY_BACKOFF_S = 0.5       # with a budget: pause before the one retry (the SDKs' first backoff)...
RETRY_MIN_LEFT_S = 1.0      # ...which is only made if this much time is left after the pause
DEFAULT_LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "llm_calls.jsonl"

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()


class LLMError(RuntimeError):
    """Any failure of an LLM call: configuration, network, API error, refusal or empty output."""


class LLMConfigError(LLMError):
    """Missing or invalid .env configuration."""


@dataclass(frozen=True)
class RoleSettings:
    role: str
    provider: str
    model: str
    api_key: str


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    stop_reason: str | None


# --------------------------------------------------------------------------- configuration

def _provider(env: Mapping[str, str], role: str) -> str | None:
    value = (env.get(f"LLM_{role.upper()}_PROVIDER") or "").strip().lower()
    if value and value not in DEFAULT_MODELS:
        raise LLMConfigError(f"LLM_{role.upper()}_PROVIDER={value!r}: use one of {', '.join(DEFAULT_MODELS)}")
    return value or None


def check_startup(env: Mapping[str, str]) -> None:
    """Refuse to start when the label and baseline roles use the same provider."""
    for role in ROLES:
        _provider(env, role)
    label, baseline = _provider(env, "label"), _provider(env, "baseline")
    if label and label == baseline:
        raise LLMConfigError(f"LLM_LABEL_PROVIDER and LLM_BASELINE_PROVIDER are both {label!r}: "
                             "the zero-shot baseline must use a different provider than the labeller")


def role_settings(role: str, env: Mapping[str, str]) -> RoleSettings:
    if role not in ROLES:
        raise LLMConfigError(f"unknown role {role!r}: use one of {', '.join(ROLES)}")
    check_startup(env)
    provider = _provider(env, role)
    if provider is None:
        raise LLMConfigError(f"LLM_{role.upper()}_PROVIDER is not set (see .env.example)")
    api_key = (env.get(KEY_VARS[provider]) or "").strip()
    if not api_key:
        raise LLMConfigError(f"{KEY_VARS[provider]} is not set (put it in .env, never in code)")
    model = (env.get(f"LLM_{role.upper()}_MODEL") or "").strip() or DEFAULT_MODELS[provider]
    return RoleSettings(role, provider, model, api_key)


def cost_usd(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if model not in PRICES or input_tokens is None or output_tokens is None:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


# --------------------------------------------------------------------------- providers

@functools.lru_cache(maxsize=None)
def _anthropic_client(api_key: str, max_retries: int = MAX_RETRIES):
    import anthropic

    return anthropic.Anthropic(api_key=api_key, max_retries=max_retries)


@functools.lru_cache(maxsize=None)
def _groq_client(api_key: str, max_retries: int = MAX_RETRIES):
    import groq

    return groq.Groq(api_key=api_key, max_retries=max_retries)


@functools.lru_cache(maxsize=None)
def _gemini_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def _call_anthropic(s: RoleSettings, prompt: str, system: str, max_tokens: int, timeout: float,
                    retries: int) -> Completion:
    kwargs = {"model": s.model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}],
              **ANTHROPIC_OPTIONS.get(s.model, {})}
    if system:
        kwargs["system"] = system
    response = _anthropic_client(s.api_key, retries).messages.create(**kwargs, timeout=timeout)
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None)
        raise LLMError(f"the model declined the request (refusal, category={category})")
    text = "".join(block.text for block in response.content if block.type == "text")
    return Completion(text, response.usage.input_tokens, response.usage.output_tokens, response.stop_reason)


def _call_groq(s: RoleSettings, prompt: str, system: str, max_tokens: int, timeout: float,
               retries: int) -> Completion:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    response = _groq_client(s.api_key, retries).chat.completions.create(
        model=s.model, messages=messages, max_completion_tokens=max_tokens, temperature=TEMPERATURE, timeout=timeout)
    choice = response.choices[0]
    usage = response.usage
    return Completion(choice.message.content or "", usage.prompt_tokens if usage else None,
                      usage.completion_tokens if usage else None, choice.finish_reason)


def _call_gemini(s: RoleSettings, prompt: str, system: str, max_tokens: int, timeout: float,
                 retries: int) -> Completion:
    del retries  # google-genai makes a single attempt unless retry_options are set
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=system or None, temperature=TEMPERATURE, max_output_tokens=max_tokens,
        http_options=types.HttpOptions(timeout=int(timeout * 1000)))
    response = _gemini_client(s.api_key).models.generate_content(model=s.model, contents=prompt, config=config)
    usage = response.usage_metadata
    output_tokens = None
    if usage is not None:  # thinking tokens are billed as output
        output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    finish = response.candidates[0].finish_reason if response.candidates else None
    return Completion(response.text or "", usage.prompt_token_count if usage else None, output_tokens,
                      str(finish) if finish is not None else None)


_CALLERS = {"anthropic": _call_anthropic, "groq": _call_groq, "gemini": _call_gemini}


def prepare(role: str) -> None:
    """Import the role's SDK and build the client of budgeted calls now (the import takes about 0.5 s on a
    laptop), so the first call with a deadline does not spend it there. Raises LLMConfigError if the role
    is not configured."""
    s = role_settings(role, os.environ)
    if s.provider == "gemini":
        _gemini_client(s.api_key)
    else:
        {"anthropic": _anthropic_client, "groq": _groq_client}[s.provider](s.api_key, 0)


# --------------------------------------------------------------------------- public API

def log_disabled() -> bool:
    return os.environ.get("LLM_LOG_DISABLED", "").strip().lower() in ("1", "true", "yes")


def _log(record: dict) -> None:
    if log_disabled():
        return
    path = Path(os.environ.get("LLM_LOG_PATH") or DEFAULT_LOG_PATH)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _log_lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as error:  # a logging problem must never break the call itself
        logger.warning("could not write the LLM call log %s: %s", path, error)


def _retryable(error: Exception) -> bool:
    """The SDKs' own rule: dropped connections, 408/409/429 and 5xx. Not a timeout: it used the time."""
    name = type(error).__name__
    if "Timeout" in name:
        return False
    status = getattr(error, "status_code", None) or getattr(error, "code", None)   # anthropic/groq, genai
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    return "Connect" in name


def _within_budget(call, budget_s: float, record: dict) -> Completion:
    """Attempts that share budget_s: no SDK retry, each attempt gets the time left, at most MAX_RETRIES
    retries, each after RETRY_BACKOFF_S and only if RETRY_MIN_LEFT_S is still left then."""
    end = time.perf_counter() + budget_s
    record["attempts"] = 1
    while True:
        try:
            return call(end - time.perf_counter(), 0)
        except Exception as error:
            if record["attempts"] > MAX_RETRIES or not _retryable(error) \
                    or end - time.perf_counter() - RETRY_BACKOFF_S < RETRY_MIN_LEFT_S:
                raise
            logger.info("retrying within the budget after %s", type(error).__name__)
        time.sleep(RETRY_BACKOFF_S)
        record["attempts"] += 1


def complete(prompt: str, role: str, system: str = "", max_tokens: int = 800, *,
             timeout: float | None = None, budget_s: float | None = None) -> str:
    """Return the model's text answer. role in {"answer", "label", "baseline"}.

    Time limits, one or the other:
    - `timeout` (default DEFAULT_TIMEOUT_S): per HTTP attempt, plus the SDK's MAX_RETRIES retries. For
      batch work without a deadline.
    - `budget_s`: the whole call, retries included, for callers with a deadline such as answer(). The SDK
      does not retry; one retry on a connection error, 408/409/429 or 5xx is made here, after a
      RETRY_BACKOFF_S pause, if RETRY_MIN_LEFT_S is still left; each attempt's timeout is the time left.
      A hanging call ends when the budget does. Call prepare(role) at start-up so the SDK import does not
      count against the first budget.
    Raises LLMError on any failure; never returns an empty string.
    """
    if timeout is not None and budget_s is not None:
        raise ValueError("pass timeout (per attempt) or budget_s (whole call), not both")
    if budget_s is not None and budget_s <= 0:
        raise ValueError(f"budget_s must be positive, got {budget_s}")
    settings = role_settings(role, os.environ)
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "role": role,
              "provider": settings.provider, "model": settings.model, "system": system, "prompt": prompt,
              "max_tokens": max_tokens, "budget_s": budget_s}
    start = time.perf_counter()
    call = functools.partial(_CALLERS[settings.provider], settings, prompt, system, max_tokens)
    try:
        if budget_s is None:
            result = call(timeout or DEFAULT_TIMEOUT_S, MAX_RETRIES)
        else:
            result = _within_budget(call, budget_s, record)
        if not result.text.strip():
            raise LLMError(f"empty response (stop_reason={result.stop_reason})")
    except Exception as error:
        record.update(latency_s=round(time.perf_counter() - start, 3), error=f"{type(error).__name__}: {error}")
        _log(record)
        if isinstance(error, LLMError):
            raise
        raise LLMError(f"{settings.provider} call failed: {type(error).__name__}: {error}") from error
    record.update(output=result.text, stop_reason=result.stop_reason, input_tokens=result.input_tokens,
                  output_tokens=result.output_tokens, latency_s=round(time.perf_counter() - start, 3),
                  cost_usd=cost_usd(settings.model, result.input_tokens, result.output_tokens), error=None)
    _log(record)
    return result.text


load_dotenv()
check_startup(os.environ)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the LLM configuration in .env")
    parser.add_argument("--check", action="store_true", help="make one tiny call per configured role")
    args = parser.parse_args()
    if not args.check:
        parser.print_help()
        return
    for role in ROLES:
        if _provider(os.environ, role) is None:
            print(f"{role:<9} not configured")
            continue
        start = time.perf_counter()
        try:
            text = complete("Reply with the single word: ok", role, max_tokens=50)
            settings = role_settings(role, os.environ)
            print(f"{role:<9} {settings.provider}/{settings.model}: {text.strip()!r} "
                  f"({time.perf_counter() - start:.1f} s)")
        except LLMError as error:
            print(f"{role:<9} FAILED: {error}")


if __name__ == "__main__":
    main()
