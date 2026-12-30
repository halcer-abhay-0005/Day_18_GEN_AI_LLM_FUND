"""Generation parameters, validated once, in one place.

Every call to a model goes through :class:`GenerationParams`. Pydantic rejects
out-of-range values, unknown keys (``extra="forbid"``) and impossible budgets
(``max_tokens > num_ctx``). The wrapper converts those rejections into
``SchemaError`` so the API can answer 400 instead of 500 — a client that asks
for ``temperature=9`` has a data problem, not a server problem.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError, model_validator

from .errors import SchemaError


class GenerationParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="0 = greedy, higher = more random")
    top_p: float = Field(default=1.0, gt=0.0, le=1.0, description="nucleus sampling mass")
    max_tokens: int = Field(default=256, ge=1, le=4096, description="hard cap on generated tokens")
    seed: int = Field(default=42, ge=0, le=2**32 - 1, description="best-effort reproducibility")
    num_ctx: int = Field(default=4096, ge=512, le=131072, description="prompt + completion window")
    stop: tuple[str, ...] = Field(default=(), description="up to 4 literal stop strings")
    think: bool = Field(default=False, description="Qwen3 reasoning trace (slower, more tokens)")

    @model_validator(mode="after")
    def _sanity(self) -> "GenerationParams":
        if self.max_tokens > self.num_ctx:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) exceeds num_ctx ({self.num_ctx}); "
                "the completion cannot be larger than the window that holds it"
            )
        if len(self.stop) > 4:
            raise ValueError("at most 4 stop sequences are supported")
        for seq in self.stop:
            if not seq:
                raise ValueError("stop sequences must be non-empty")
            if len(seq) > 64:
                raise ValueError(f"stop sequence too long ({len(seq)} chars, max 64)")
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def build_params(defaults: dict[str, Any], overrides: dict[str, Any] | None = None) -> GenerationParams:
    """Merge defaults with caller overrides and validate the result."""
    merged = {**defaults, **(overrides or {})}
    try:
        return GenerationParams(**merged)
    except PydanticValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<params>'}: {err['msg']}" for err in exc.errors()
        )
        raise SchemaError(f"invalid generation parameters: {problems}", field="params") from None
