"""The inference wrapper: validation, retries, telemetry and cost.

One object owns everything a caller must not have to remember: which backend,
which defaults, how many retries, where the run log lives, and how much the
call cost. Every call produces a :class:`Run` with the raw text *and* a flat
record that is appended to ``results/runs.jsonl`` — so the evaluation report
can be reconstructed from disk, not from memory.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .client import Backend, GenerationResult, build_backend
from .config import Settings, resolve_path
from .errors import BackendError, SchemaError
from .params import GenerationParams, build_params

MAX_PROMPT_CHARS = 200_000


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def estimate_cost(prompt_tokens: int, completion_tokens: int, settings: Settings) -> float:
    """USD for one call. Local models price at 0.0 by default."""
    price_in, price_out = settings.price_table
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000


@dataclass
class Run:
    text: str
    result: GenerationResult
    params: GenerationParams
    record: dict[str, Any]

    @property
    def prompt_tokens(self) -> int:
        return self.result.prompt_tokens

    @property
    def completion_tokens(self) -> int:
        return self.result.completion_tokens

    @property
    def latency_s(self) -> float:
        return self.result.latency_s

    @property
    def cost_usd(self) -> float:
        return float(self.record["cost_usd"])


class InferenceWrapper:
    """Validated, logged access to one model."""

    def __init__(
        self,
        settings: Settings | None = None,
        backend: Backend | None = None,
        *,
        retry_sleep: float = 0.5,
        log_path: str | Path | None = None,
        write_log: bool = True,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.backend = backend or build_backend(self.settings)
        self.retry_sleep = retry_sleep
        self.write_log = write_log
        self.log_path = Path(resolve_path(log_path or self.settings.log_path))

    # ------------------------------------------------------------------ core
    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        **overrides: Any,
    ) -> Run:
        if not isinstance(prompt, str):
            raise SchemaError("prompt must be a string", field="prompt")
        if not prompt.strip():
            raise SchemaError("prompt must not be empty", field="prompt")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise SchemaError(
                f"prompt is {len(prompt)} characters; the limit is {MAX_PROMPT_CHARS}",
                field="prompt",
                details={"max_chars": MAX_PROMPT_CHARS},
            )
        if system is not None and not isinstance(system, str):
            raise SchemaError("system must be a string", field="system")

        params = build_params(self.settings.generation_defaults(), overrides)
        run_id = uuid.uuid4().hex[:12]
        attempts = 0
        last_error: BackendError | None = None

        for attempt in range(1, self.settings.max_retries + 2):
            attempts = attempt
            try:
                result = self.backend.generate(prompt, params, system=system)
                record = self._record(run_id, prompt, system, params, result, attempts)
                self._append(record)
                return Run(text=result.text, result=result, params=params, record=record)
            except BackendError as exc:
                last_error = exc
                if not exc.retryable or attempt == self.settings.max_retries + 1:
                    record = self._error_record(run_id, prompt, system, params, exc, attempts)
                    self._append(record)
                    raise
                time.sleep(self.retry_sleep * (2 ** (attempt - 1)))

        raise last_error  # pragma: no cover - loop always returns or raises

    def chat(self, prompt: str, system: str | None = None, **overrides: Any) -> Run:
        return self.generate(prompt, system=system, **overrides)

    # --------------------------------------------------------------- records
    def _base_record(
        self,
        run_id: str,
        prompt: str,
        system: str | None,
        params: GenerationParams,
        attempts: int,
    ) -> dict[str, Any]:
        return {
            "ts": _utc_now(),
            "run_id": run_id,
            "backend": self.settings.backend,
            "model": self.settings.model,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
            "prompt_chars": len(prompt),
            "prompt_preview": prompt[:120],
            "system_present": system is not None,
            "params": params.as_dict(),
            "deterministic_requested": params.temperature == 0.0,
            "attempts": attempts,
        }

    def _record(
        self,
        run_id: str,
        prompt: str,
        system: str | None,
        params: GenerationParams,
        result: GenerationResult,
        attempts: int,
    ) -> dict[str, Any]:
        record = self._base_record(run_id, prompt, system, params, attempts)
        record.update(
            {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "finish_reason": result.finish_reason,
                "latency_s": round(result.latency_s, 3),
                "load_s": round(result.load_s, 3) if result.load_s is not None else None,
                "eval_s": round(result.eval_s, 3) if result.eval_s is not None else None,
                "tokens_per_s": round(result.tokens_per_s, 2) if result.tokens_per_s else None,
                "cost_usd": round(estimate_cost(result.prompt_tokens, result.completion_tokens, self.settings), 9),
                "error": None,
            }
        )
        return record

    def _error_record(
        self,
        run_id: str,
        prompt: str,
        system: str | None,
        params: GenerationParams,
        exc: BackendError,
        attempts: int,
    ) -> dict[str, Any]:
        record = self._base_record(run_id, prompt, system, params, attempts)
        record.update(
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "finish_reason": "error",
                "latency_s": None,
                "load_s": None,
                "eval_s": None,
                "tokens_per_s": None,
                "cost_usd": 0.0,
                "error": {"message": exc.message, "status_code": exc.status_code, "retryable": exc.retryable},
            }
        )
        return record

    def _append(self, record: dict[str, Any]) -> None:
        if not self.write_log:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- extras
    def describe(self) -> dict[str, Any]:
        return {
            "settings": self.settings.redacted(),
            "backend": self.backend.name,
            "log_path": str(self.log_path),
        }

    def close(self) -> None:
        client = getattr(self.backend, "_client", None)
        if client is not None:
            client.close()
