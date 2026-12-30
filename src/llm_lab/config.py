"""Environment-only configuration.

There is no default API key, no key literal anywhere in this repository, and
no code path that reads a credential from source. ``Settings.from_env()`` is
the single constructor used by scripts and by the API, and it fails loudly on
typos (``LLM_TEMPERATUR``) instead of silently ignoring them.

Precedence: real environment variables > local ``.env`` file > defaults.
The ``.env`` file is git-ignored; ``.env.example`` is the committed template.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError as PydanticValidationError, model_validator

from .errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = ROOT / ".env"

#: Env var -> Settings field. Anything else starting with ``LLM_`` is a typo.
_ENV_MAP: dict[str, str] = {
    "LLM_BACKEND": "backend",
    "LLM_MODEL": "model",
    "LLM_BASE_URL": "base_url",
    "LLM_API_KEY": "api_key",
    "LLM_TIMEOUT_S": "timeout_s",
    "LLM_MAX_RETRIES": "max_retries",
    "LLM_TEMPERATURE": "temperature",
    "LLM_TOP_P": "top_p",
    "LLM_MAX_TOKENS": "max_tokens",
    "LLM_SEED": "seed",
    "LLM_NUM_CTX": "num_ctx",
    "LLM_STOP": "stop",
    "LLM_THINK": "think",
    "LLM_PRICE_IN_PER_MTOK": "price_in_per_mtok",
    "LLM_PRICE_OUT_PER_MTOK": "price_out_per_mtok",
    "LLM_LOG_PATH": "log_path",
    "LLM_EMBED_MODEL": "embed_model",
}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def load_env_file(path: Path | None) -> dict[str, str]:
    """Parse a minimal ``KEY=VALUE`` file (comments, quotes, ``export``)."""
    if path is None or not Path(path).exists():
        return {}
    values: dict[str, str] = {}
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise ConfigError(f"{Path(path).name}:{lineno}: expected KEY=VALUE, got {raw!r}")
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def _as_bool(field: str, value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ConfigError(f"{field}: expected a boolean, got {value!r}")


def _coerce(field: str, value: str) -> Any:
    if field == "stop":
        return tuple(part for part in value.split("|") if part)
    if field == "think":
        return _as_bool(field, value)
    if field in {"timeout_s", "temperature", "top_p", "price_in_per_mtok", "price_out_per_mtok"}:
        try:
            return float(value)
        except ValueError:
            raise ConfigError(f"{field}: expected a number, got {value!r}") from None
    if field in {"max_retries", "max_tokens", "seed", "num_ctx"}:
        try:
            return int(value)
        except ValueError:
            raise ConfigError(f"{field}: expected an integer, got {value!r}") from None
    return value


class Settings(BaseModel):
    """Validated runtime settings. Immutable once built."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["ollama", "openai"] = "ollama"
    model: str = Field(default="qwen3:8b", min_length=1, max_length=128)
    base_url: str = Field(default="http://127.0.0.1:11434", pattern=r"^https?://")
    api_key: SecretStr | None = None
    embed_model: str = Field(default="nomic-embed-text:v1.5", min_length=1)

    timeout_s: float = Field(default=120.0, gt=0, le=600)
    max_retries: int = Field(default=2, ge=0, le=5)

    # Generation defaults. These are the documented "output settings".
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    num_ctx: int = Field(default=4096, ge=512, le=131072)
    stop: tuple[str, ...] = ()
    think: bool = False

    # Cost model. Zero for a local model; set for a hosted backend.
    price_in_per_mtok: float = Field(default=0.0, ge=0)
    price_out_per_mtok: float = Field(default=0.0, ge=0)

    log_path: str = "results/runs.jsonl"

    @model_validator(mode="after")
    def _check_backend_credentials(self) -> "Settings":
        if self.backend == "openai" and self.api_key is None:
            raise ValueError("backend='openai' requires LLM_API_KEY (put it in .env, never in source)")
        if self.max_tokens > self.num_ctx:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) cannot exceed num_ctx ({self.num_ctx}): "
                "the completion shares the context window with the prompt"
            )
        if len(self.stop) > 4:
            raise ValueError("at most 4 stop sequences are supported")
        for seq in self.stop:
            if not seq:
                raise ValueError("stop sequences must be non-empty")
            if len(seq) > 64:
                raise ValueError(f"stop sequence too long ({len(seq)} chars, max 64)")
        return self

    # ------------------------------------------------------------------ env
    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        env_file: Path | None = DEFAULT_ENV_FILE,
    ) -> "Settings":
        file_values = load_env_file(env_file)
        process_env = dict(os.environ) if env is None else dict(env)
        merged = {**file_values, **process_env}

        data: dict[str, Any] = {}
        unknown: list[str] = []
        for key, value in merged.items():
            if not key.startswith("LLM_"):
                continue
            field = _ENV_MAP.get(key)
            if field is None:
                unknown.append(key)
                continue
            if value == "":
                continue  # empty means "unset", so .env.example can ship blanks
            data[field] = _coerce(field, value)
        if unknown:
            known = ", ".join(sorted(_ENV_MAP))
            raise ConfigError(
                f"unknown configuration key(s): {', '.join(sorted(unknown))}. Known keys: {known}"
            )

        try:
            return cls(**data)
        except PydanticValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in exc.errors()
            )
            raise ConfigError(f"invalid configuration: {problems}") from None

    # -------------------------------------------------------------- helpers
    def redacted(self) -> dict[str, Any]:
        """Settings safe to log or return over HTTP."""
        payload = self.model_dump(mode="json", exclude={"api_key"})
        payload["api_key"] = "set" if self.api_key is not None else None
        return payload

    def generation_defaults(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "num_ctx": self.num_ctx,
            "stop": self.stop,
            "think": self.think,
        }

    @property
    def price_table(self) -> tuple[float, float]:
        """(USD per 1M input tokens, USD per 1M output tokens)."""
        return self.price_in_per_mtok, self.price_out_per_mtok


def resolve_path(value: str | Path) -> Path:
    """Resolve a possibly-relative path against the repository root."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path
