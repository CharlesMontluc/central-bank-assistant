"""Tests for common/llm.py. No network: provider clients are replaced by fakes that record requests, and
one test runs the real SDK against a local server that never answers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from common import llm

ROOT = Path(__file__).resolve().parents[1]
LLM_VARS = [f"LLM_{role.upper()}_{kind}" for role in llm.ROLES for kind in ("PROVIDER", "MODEL")] \
    + list(llm.KEY_VARS.values())


@pytest.fixture
def log_path(monkeypatch, tmp_path) -> Path:
    """Clean LLM environment (the developer's .env must not leak into tests) and a temporary call log."""
    for var in LLM_VARS + ["LLM_LOG_DISABLED"]:
        monkeypatch.delenv(var, raising=False)
    path = tmp_path / "llm_calls.jsonl"
    monkeypatch.setenv("LLM_LOG_PATH", str(path))
    return path


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Recorder:
    """Stands in for an SDK method: records keyword arguments, returns a response or raises.
    `errors` are raised by the next calls, one each, before `error` / the response."""

    def __init__(self, response=None, error: Exception | None = None):
        self.calls: list[dict] = []
        self.clients: list[int] = []        # max_retries of the client behind each call
        self.response, self.error, self.errors = response, error, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        if self.error is not None:
            raise self.error
        return self.response


def anthropic_response(text="Rates were unchanged [1].", stop_reason="end_turn"):
    content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(content=content, stop_reason=stop_reason, stop_details=None,
                           usage=SimpleNamespace(input_tokens=1000, output_tokens=200))


@pytest.fixture
def fake_anthropic(monkeypatch, log_path):
    monkeypatch.setenv("LLM_ANSWER_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret")
    create = Recorder(anthropic_response())

    def client(key, max_retries=llm.MAX_RETRIES):
        create.clients.append(max_retries)
        return SimpleNamespace(messages=SimpleNamespace(create=create))

    monkeypatch.setattr(llm, "_anthropic_client", client)
    return create


# --------------------------------------------------------------------------- configuration

def test_startup_refuses_same_label_and_baseline_provider():
    with pytest.raises(llm.LLMConfigError, match="different provider"):
        llm.check_startup({"LLM_LABEL_PROVIDER": "Gemini", "LLM_BASELINE_PROVIDER": "gemini"})


def test_startup_accepts_unset_or_different_providers():
    llm.check_startup({})  # the Space only configures the answer role
    llm.check_startup({"LLM_ANSWER_PROVIDER": "anthropic"})
    llm.check_startup({"LLM_LABEL_PROVIDER": "anthropic", "LLM_BASELINE_PROVIDER": "gemini"})


def test_unknown_provider_is_rejected():
    with pytest.raises(llm.LLMConfigError, match="openai"):
        llm.check_startup({"LLM_ANSWER_PROVIDER": "openai"})


def test_module_refuses_to_load_when_label_equals_baseline():
    env = {k: v for k, v in os.environ.items() if k not in LLM_VARS}
    env.update(LLM_LABEL_PROVIDER="groq", LLM_BASELINE_PROVIDER="groq")
    result = subprocess.run([sys.executable, "-c", "import common.llm"], cwd=ROOT, env=env,
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "LLM_BASELINE_PROVIDER" in result.stderr


SPACE_SCRIPT = """
from types import SimpleNamespace
from common import llm
response = SimpleNamespace(content=[SimpleNamespace(type="text", text="ok")], stop_reason="end_turn",
                           stop_details=None, usage=SimpleNamespace(input_tokens=5, output_tokens=1))
llm._anthropic_client = lambda key, max_retries=1: SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: response))
print(llm.complete("ping", "answer"))
for role in ("label", "baseline"):
    try:
        llm.complete("ping", role)
    except llm.LLMConfigError as error:
        print(role, "->", error)
"""


def test_space_case_only_the_answer_role_is_configured(tmp_path):
    """On the Space only LLM_ANSWER_PROVIDER and its key exist: import and answer calls work, other roles fail clearly."""
    env = {k: v for k, v in os.environ.items() if k not in LLM_VARS}
    env.update({var: "" for var in LLM_VARS})  # set but empty, so a local .env cannot fill them in
    env.update(LLM_ANSWER_PROVIDER="anthropic", ANTHROPIC_API_KEY="sk-space", LLM_LOG_PATH=str(tmp_path / "log.jsonl"))
    result = subprocess.run([sys.executable, "-c", SPACE_SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    answer, label, baseline = result.stdout.splitlines()
    assert answer == "ok"
    assert "LLM_LABEL_PROVIDER is not set" in label
    assert "LLM_BASELINE_PROVIDER is not set" in baseline


def test_role_settings_errors():
    with pytest.raises(llm.LLMConfigError, match="unknown role"):
        llm.role_settings("summary", {"LLM_ANSWER_PROVIDER": "anthropic"})
    with pytest.raises(llm.LLMConfigError, match="LLM_LABEL_PROVIDER is not set"):
        llm.role_settings("label", {"LLM_ANSWER_PROVIDER": "anthropic"})
    with pytest.raises(llm.LLMConfigError, match="ANTHROPIC_API_KEY"):
        llm.role_settings("answer", {"LLM_ANSWER_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "  "})


def test_role_settings_default_and_overridden_model():
    env = {"LLM_ANSWER_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k",
           "LLM_BASELINE_PROVIDER": "gemini", "GEMINI_API_KEY": "g", "LLM_BASELINE_MODEL": "gemini-3.8-flash"}
    assert llm.role_settings("answer", env).model == "claude-haiku-5-5"
    assert llm.role_settings("baseline", env).model == "gemini-3.8-flash"


def test_cost_from_usage():
    assert llm.cost_usd("claude-haiku-5-5", 1000, 200) == pytest.approx(0.0002)
    assert llm.cost_usd("llama-3.3-70b-versatile", 1000, 200) is None


# --------------------------------------------------------------------------- calls

def test_anthropic_request_never_sends_sampling_parameters(fake_anthropic):
    text = llm.complete("Question?", "answer", system="Use only the passages.")
    assert text == "Rates were unchanged [1]."  # thinking blocks are skipped
    kwargs = fake_anthropic.calls[0]
    assert not {"temperature", "top_p", "top_k"} & kwargs.keys()
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["system"] == "Use only the passages."
    assert kwargs["messages"] == [{"role": "user", "content": "Question?"}]
    assert kwargs["output_config"] == {"effort": "low"} and kwargs["thinking"] == {"type": "disabled"}
    assert kwargs["timeout"] == llm.DEFAULT_TIMEOUT_S


def test_anthropic_omits_empty_system_and_passes_timeout(fake_anthropic):
    llm.complete("Question?", "answer", max_tokens=300, timeout=4.5)
    kwargs = fake_anthropic.calls[0]
    assert "system" not in kwargs
    assert kwargs["max_tokens"] == 300 and kwargs["timeout"] == 4.5


def test_refusal_and_empty_output_raise(fake_anthropic):
    fake_anthropic.response = anthropic_response(stop_reason="refusal")
    with pytest.raises(llm.LLMError, match="declined"):
        llm.complete("Question?", "answer")
    fake_anthropic.response = anthropic_response(text="  ", stop_reason="max_tokens")
    with pytest.raises(llm.LLMError, match="empty response"):
        llm.complete("Question?", "answer")


def test_call_is_logged_with_usage_and_cost_but_not_the_key(fake_anthropic, log_path):
    llm.complete("Question?", "answer", system="S")
    (record,) = records(log_path)
    assert record["role"] == "answer" and record["model"] == "claude-haiku-5-5"
    assert record["prompt"] == "Question?" and record["output"] == "Rates were unchanged [1]."
    assert (record["input_tokens"], record["output_tokens"]) == (1000, 200)
    assert record["cost_usd"] == pytest.approx(0.0002)
    assert record["latency_s"] >= 0 and record["error"] is None
    assert "sk-test-secret" not in log_path.read_text(encoding="utf-8")


def test_provider_error_becomes_llm_error_and_is_logged(fake_anthropic, log_path):
    fake_anthropic.error = ConnectionError("network down")
    with pytest.raises(llm.LLMError, match="network down") as caught:
        llm.complete("Question?", "answer")
    assert isinstance(caught.value.__cause__, ConnectionError)
    (record,) = records(log_path)
    assert "network down" in record["error"] and "output" not in record


def test_missing_key_raises_config_error(log_path, monkeypatch):
    monkeypatch.setenv("LLM_ANSWER_PROVIDER", "anthropic")
    with pytest.raises(llm.LLMConfigError, match="ANTHROPIC_API_KEY"):
        llm.complete("Question?", "answer")


def test_groq_request_uses_temperature_zero(monkeypatch, log_path):
    monkeypatch.setenv("LLM_BASELINE_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hawkish"), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=2))
    create = Recorder(response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "_groq_client", lambda key, max_retries=llm.MAX_RETRIES: client)
    assert llm.complete("Sentence", "baseline", system="Classify.", max_tokens=10) == "hawkish"
    kwargs = create.calls[0]
    assert kwargs["temperature"] == 0.0 and kwargs["max_completion_tokens"] == 10
    assert kwargs["messages"] == [{"role": "system", "content": "Classify."}, {"role": "user", "content": "Sentence"}]


def test_gemini_request_and_thinking_tokens_billed_as_output(monkeypatch, log_path):
    monkeypatch.setenv("LLM_BASELINE_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    response = SimpleNamespace(
        text="dovish", candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=2, thoughts_token_count=5))
    generate = Recorder(response)
    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    monkeypatch.setattr(llm, "_gemini_client", lambda key: client)
    assert llm.complete("Sentence", "baseline", system="Classify.", max_tokens=20, timeout=2) == "dovish"
    config = generate.calls[0]["config"]
    assert config.temperature == 0.0 and config.max_output_tokens == 20
    assert config.system_instruction == "Classify." and config.http_options.timeout == 2000
    (record,) = records(log_path)
    assert record["output_tokens"] == 7


# --------------------------------------------------------------------------- time limits

class StatusError(Exception):
    """Like the SDKs' APIStatusError: carries status_code."""

    def __init__(self, status_code: int):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class APITimeoutError(Exception):
    pass


class APIConnectionError(Exception):
    pass


def test_without_budget_the_timeout_is_per_attempt_and_the_sdk_retries(fake_anthropic):
    llm.complete("Question?", "answer")
    assert fake_anthropic.calls[0]["timeout"] == llm.DEFAULT_TIMEOUT_S <= 15
    assert fake_anthropic.clients == [llm.MAX_RETRIES]


def test_budget_turns_sdk_retries_off_and_retries_once_within_it(fake_anthropic, log_path):
    fake_anthropic.errors = [StatusError(529)]                   # overloaded, then answered
    assert llm.complete("Question?", "answer", budget_s=5.0) == "Rates were unchanged [1]."
    first, second = (call["timeout"] for call in fake_anthropic.calls)
    assert fake_anthropic.clients == [0, 0]
    assert 4.5 < first <= 5.0 and second <= first - llm.RETRY_BACKOFF_S  # each attempt: the time left
    (record,) = records(log_path)
    assert record["attempts"] == 2 and record["budget_s"] == 5.0


@pytest.mark.parametrize("error", [APITimeoutError("timed out"), StatusError(400), StatusError(401),
                                   ValueError("bad output")])
def test_budget_does_not_retry_timeouts_or_client_errors(fake_anthropic, error):
    fake_anthropic.errors = [error]
    with pytest.raises(llm.LLMError):
        llm.complete("Question?", "answer", budget_s=5.0)
    assert len(fake_anthropic.calls) == 1


def test_budget_retries_at_most_once_and_only_with_time_left(fake_anthropic, monkeypatch):
    fake_anthropic.errors = [APIConnectionError("reset"), StatusError(503), StatusError(503)]
    with pytest.raises(llm.LLMError, match="503"):
        llm.complete("Question?", "answer", budget_s=5.0)
    assert len(fake_anthropic.calls) == 2
    fake_anthropic.calls.clear()
    fake_anthropic.errors = [StatusError(503)]
    monkeypatch.setattr(llm, "RETRY_MIN_LEFT_S", 10.0)
    with pytest.raises(llm.LLMError):
        llm.complete("Question?", "answer", budget_s=5.0)
    assert len(fake_anthropic.calls) == 1


def test_timeout_and_budget_are_exclusive_and_the_budget_positive(fake_anthropic):
    with pytest.raises(ValueError, match="not both"):
        llm.complete("Question?", "answer", timeout=3.0, budget_s=3.0)
    with pytest.raises(ValueError, match="positive"):
        llm.complete("Question?", "answer", budget_s=0)
    assert fake_anthropic.calls == []


def test_prepare_builds_the_budgeted_client_without_calling(fake_anthropic):
    llm.prepare("answer")
    assert fake_anthropic.clients == [0] and fake_anthropic.calls == []
    with pytest.raises(llm.LLMConfigError, match="LLM_LABEL_PROVIDER"):
        llm.prepare("label")


def test_a_hanging_call_ends_with_its_budget(monkeypatch, log_path):
    """Real anthropic SDK against a local server that never answers: one HTTP attempt, and the call
    returns when its budget is spent instead of retrying past it."""
    pytest.importorskip("anthropic")
    release, hits = threading.Event(), []

    class Hang(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(time.perf_counter())
            release.wait(10)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Hang)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LLM_ANSWER_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-hang-test")
    llm._anthropic_client.cache_clear()
    try:
        llm.prepare("answer")                                    # as rag.warm_up() does
        start = time.perf_counter()
        with pytest.raises(llm.LLMError, match="Timeout"):
            llm.complete("ping", "answer", budget_s=1.5)
        elapsed = time.perf_counter() - start
    finally:
        release.set()
        server.shutdown()
        llm._anthropic_client.cache_clear()
    assert 1.4 < elapsed < 2.0
    assert len(hits) == 1
    (record,) = records(log_path)
    assert record["attempts"] == 1


# --------------------------------------------------------------------------- call log

@pytest.mark.parametrize("value, written", [("1", False), ("true", False), ("0", True), ("", True)])
def test_llm_log_disabled(fake_anthropic, log_path, monkeypatch, value, written):
    monkeypatch.setenv("LLM_LOG_DISABLED", value)
    assert llm.complete("Question?", "answer") == "Rates were unchanged [1]."
    assert log_path.exists() is written
