"""Shared fixtures. No test calls a real model: the backend is always faked."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from llm_lab.client import GenerationResult
from llm_lab.config import Settings
from llm_lab.errors import BackendError
from llm_lab.params import GenerationParams
from llm_lab.wrapper import InferenceWrapper


class FakeBackend:
    """Deterministic stand-in for Ollama; records every call."""

    name = "fake"
    model = "fake-1"

    def __init__(
        self,
        text: str = "pong",
        *,
        prompt_tokens: int = 11,
        completion_tokens: int = 3,
        fail_times: int = 0,
        error: BackendError | None = None,
        finish_reason: str = "stop",
    ) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.fail_times = fail_times
        self.error = error
        self.finish_reason = finish_reason
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, params: GenerationParams, system: str | None = None) -> GenerationResult:
        self.calls.append({"prompt": prompt, "params": params, "system": system})
        if self.fail_times > 0:
            self.fail_times -= 1
            raise BackendError("transient failure", backend=self.name, retryable=True)
        if self.error is not None:
            raise self.error
        return GenerationResult(
            text=self.text,
            model=self.model,
            backend=self.name,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            finish_reason=self.finish_reason,
            latency_s=0.01,
            load_s=0.0,
            eval_s=0.005,
            meta={},
        )


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(log_path=str(tmp_path / "runs.jsonl"))


@pytest.fixture()
def wrapper(settings: Settings, tmp_path: Path) -> InferenceWrapper:
    return InferenceWrapper(
        settings,
        backend=FakeBackend(),
        retry_sleep=0.0,
        log_path=tmp_path / "runs.jsonl",
    )
