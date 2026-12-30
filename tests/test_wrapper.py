"""Wrapper behaviour: validation, retries, telemetry, cost."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_lab.config import Settings
from llm_lab.errors import BackendError, SchemaError
from llm_lab.wrapper import InferenceWrapper, estimate_cost

from conftest import FakeBackend


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_generate_returns_text_and_writes_one_record(tmp_path: Path, settings: Settings):
    backend = FakeBackend(text="pong", prompt_tokens=20, completion_tokens=4)
    wrapper = InferenceWrapper(settings, backend=backend, log_path=tmp_path / "runs.jsonl")
    run = wrapper.generate("Reply with pong", max_tokens=8)

    assert run.text == "pong"
    assert run.prompt_tokens == 20
    assert run.completion_tokens == 4
    assert run.cost_usd == 0.0

    records = read_log(tmp_path / "runs.jsonl")
    assert len(records) == 1
    record = records[0]
    assert record["error"] is None
    assert record["params"]["max_tokens"] == 8
    assert record["deterministic_requested"] is True
    assert record["prompt_chars"] == len("Reply with pong")
    assert len(record["prompt_sha256"]) == 16
    assert backend.calls[0]["params"].max_tokens == 8


def test_cost_uses_the_price_table():
    settings = Settings(price_in_per_mtok=3.0, price_out_per_mtok=15.0)
    assert estimate_cost(1000, 500, settings) == pytest.approx(0.003 + 0.0075)
    assert estimate_cost(0, 0, settings) == 0.0


def test_cost_recorded_in_telemetry(tmp_path: Path):
    settings = Settings(price_in_per_mtok=3.0, price_out_per_mtok=15.0, log_path=str(tmp_path / "runs.jsonl"))
    wrapper = InferenceWrapper(
        settings, backend=FakeBackend(prompt_tokens=1000, completion_tokens=500), log_path=tmp_path / "runs.jsonl"
    )
    run = wrapper.generate("hello")
    assert run.cost_usd == pytest.approx(0.0105, abs=1e-9)
    assert read_log(tmp_path / "runs.jsonl")[0]["cost_usd"] == pytest.approx(0.0105, abs=1e-9)


def test_retryable_error_is_retried(tmp_path: Path):
    settings = Settings(max_retries=2, log_path=str(tmp_path / "runs.jsonl"))
    backend = FakeBackend(fail_times=2)
    wrapper = InferenceWrapper(settings, backend=backend, retry_sleep=0.0, log_path=tmp_path / "runs.jsonl")

    run = wrapper.generate("hello")
    assert run.text == "pong"
    assert run.record["attempts"] == 3
    assert len(backend.calls) == 3


def test_retries_exhausted_raises_and_logs_the_error(tmp_path: Path):
    settings = Settings(max_retries=1, log_path=str(tmp_path / "runs.jsonl"))
    backend = FakeBackend(fail_times=5)
    wrapper = InferenceWrapper(settings, backend=backend, retry_sleep=0.0, log_path=tmp_path / "runs.jsonl")

    with pytest.raises(BackendError):
        wrapper.generate("hello")
    assert len(backend.calls) == 2
    record = read_log(tmp_path / "runs.jsonl")[0]
    assert record["finish_reason"] == "error"
    assert record["error"]["retryable"] is True


def test_non_retryable_error_is_not_retried(tmp_path: Path):
    settings = Settings(max_retries=3, log_path=str(tmp_path / "runs.jsonl"))
    backend = FakeBackend(error=BackendError("bad model", retryable=False, status_code=404))
    wrapper = InferenceWrapper(settings, backend=backend, retry_sleep=0.0, log_path=tmp_path / "runs.jsonl")

    with pytest.raises(BackendError):
        wrapper.generate("hello")
    assert len(backend.calls) == 1


@pytest.mark.parametrize("prompt", ["", "   ", "\n\t "])
def test_empty_prompt_is_a_schema_error_and_never_calls_the_model(prompt: str, wrapper: InferenceWrapper):
    backend = wrapper.backend
    with pytest.raises(SchemaError, match="prompt"):
        wrapper.generate(prompt)
    assert backend.calls == []  # type: ignore[attr-defined]


def test_overlong_prompt_rejected(wrapper: InferenceWrapper):
    with pytest.raises(SchemaError, match="limit"):
        wrapper.generate("x" * 200_001)


def test_invalid_override_rejected_before_calling(wrapper: InferenceWrapper):
    with pytest.raises(SchemaError, match="temperature"):
        wrapper.generate("hello", temperature=9)
    assert wrapper.backend.calls == []  # type: ignore[attr-defined]


def test_system_prompt_is_forwarded(tmp_path: Path):
    settings = Settings(log_path=str(tmp_path / "runs.jsonl"))
    backend = FakeBackend()
    wrapper = InferenceWrapper(settings, backend=backend, log_path=tmp_path / "runs.jsonl")
    wrapper.generate("hi", system="You are terse.")
    assert backend.calls[0]["system"] == "You are terse."
    assert read_log(tmp_path / "runs.jsonl")[0]["system_present"] is True


def test_logging_can_be_disabled(tmp_path: Path):
    wrapper = InferenceWrapper(
        Settings(log_path=str(tmp_path / "runs.jsonl")),
        backend=FakeBackend(),
        log_path=tmp_path / "runs.jsonl",
        write_log=False,
    )
    wrapper.generate("hello")
    assert not (tmp_path / "runs.jsonl").exists()


def test_describe_does_not_leak_the_key(tmp_path: Path):
    settings = Settings(backend="openai", api_key="sk-live-should-not-appear", log_path=str(tmp_path / "runs.jsonl"))
    wrapper = InferenceWrapper(settings, backend=FakeBackend(), log_path=tmp_path / "runs.jsonl")
    described = json.dumps(wrapper.describe())
    assert "sk-live-should-not-appear" not in described
    assert '"api_key": "set"' in described
