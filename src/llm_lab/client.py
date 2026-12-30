"""HTTP backends: local Ollama and any OpenAI-compatible chat endpoint.

Both expose the same ``generate()`` signature, so the wrapper, the evaluation
runner and the API never know which one is in use. That is also how the
project avoids hard-coding a vendor: the backend is a configuration choice
(``LLM_BACKEND``), not a code path.

Only the Ollama backend is exercised in this submission (it is local and free).
The OpenAI-compatible backend exists so the same code can point at a hosted
model by setting ``LLM_BACKEND=openai``, ``LLM_BASE_URL`` and ``LLM_API_KEY``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .errors import BackendError
from .params import GenerationParams

#: Response keys that are big and not useful in a log.
_DROP_FROM_RAW = {"context", "message", "response", "embeddings"}


@dataclass(frozen=True)
class GenerationResult:
    text: str
    model: str
    backend: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    latency_s: float
    load_s: float | None = None
    eval_s: float | None = None
    created_at: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_per_s(self) -> float | None:
        if not self.eval_s or self.completion_tokens == 0:
            return None
        return self.completion_tokens / self.eval_s

    @property
    def truncated(self) -> bool:
        return self.finish_reason in {"length", "max_tokens"}


class Backend(Protocol):
    name: str
    model: str

    def generate(self, prompt: str, params: GenerationParams, system: str | None = None) -> GenerationResult:
        ...


def _trim(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key not in _DROP_FROM_RAW}


class OllamaBackend:
    """Local model served by Ollama's ``/api/chat``."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3:8b",
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self._client = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)

    # ------------------------------------------------------------------ chat
    def generate(self, prompt: str, params: GenerationParams, system: str | None = None) -> GenerationResult:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "num_predict": params.max_tokens,
            "seed": params.seed,
            "num_ctx": params.num_ctx,
        }
        if params.stop:
            options["stop"] = list(params.stop)

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": params.think,
            "options": options,
        }

        started = time.perf_counter()
        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException:
            raise BackendError(
                f"ollama timed out after {self._client.timeout.read}s",
                backend=self.name,
                retryable=True,
            ) from None
        except httpx.HTTPError as exc:
            raise BackendError(
                f"ollama is not reachable at {self._client.base_url} ({type(exc).__name__}); "
                "start it with `ollama serve`",
                backend=self.name,
                retryable=True,
                detail=str(exc),
            ) from None
        latency = time.perf_counter() - started

        if response.status_code >= 400:
            detail = response.text[:400]
            if response.status_code == 404:
                raise BackendError(
                    f"model {self.model!r} is not installed; run `ollama pull {self.model}`",
                    backend=self.name,
                    status_code=404,
                    retryable=False,
                    detail=detail,
                )
            raise BackendError(
                f"ollama returned HTTP {response.status_code}",
                backend=self.name,
                status_code=response.status_code,
                retryable=response.status_code >= 500 or response.status_code == 429,
                detail=detail,
            )

        try:
            data = response.json()
        except ValueError:
            raise BackendError(
                "ollama returned a non-JSON body", backend=self.name, retryable=True, detail=response.text[:200]
            ) from None

        if data.get("error"):
            raise BackendError(f"ollama error: {data['error']}", backend=self.name, retryable=False)

        message = data.get("message") or {}
        text = message.get("content", "")
        thinking = message.get("thinking") or ""
        if not isinstance(text, str):
            raise BackendError("ollama response has no message.content", backend=self.name, retryable=False)

        return GenerationResult(
            text=text,
            model=data.get("model", self.model),
            backend=self.name,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            finish_reason=str(data.get("done_reason") or "stop"),
            latency_s=latency,
            load_s=(data.get("load_duration") or 0) / 1e9,
            eval_s=(data.get("eval_duration") or 0) / 1e9,
            created_at=data.get("created_at"),
            meta={**_trim(data), "thinking_chars": len(thinking)},
        )

    # ------------------------------------------------------------- embeddings
    def embed(self, texts: list[str], model: str = "nomic-embed-text:v1.5") -> list[list[float]]:
        try:
            response = self._client.post("/api/embed", json={"model": model, "input": texts})
        except httpx.HTTPError as exc:
            raise BackendError(
                f"embedding request failed ({type(exc).__name__}); is `{model}` pulled?",
                backend=self.name,
                retryable=True,
                detail=str(exc),
            ) from None
        if response.status_code >= 400:
            raise BackendError(
                f"embedding model returned HTTP {response.status_code}",
                backend=self.name,
                status_code=response.status_code,
                retryable=response.status_code >= 500,
                detail=response.text[:400],
            )
        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            raise BackendError("embedding response has no 'embeddings'", backend=self.name, retryable=False)
        return embeddings


class OpenAICompatibleBackend:
    """Any ``/chat/completions`` endpoint (OpenAI, vLLM, LM Studio, ...)."""

    name = "openai"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"}
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s, headers=headers
        )

    def generate(self, prompt: str, params: GenerationParams, system: str | None = None) -> GenerationResult:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
            "seed": params.seed,
        }
        if params.stop:
            payload["stop"] = list(params.stop)

        started = time.perf_counter()
        try:
            response = self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException:
            raise BackendError(
                f"hosted model timed out after {self._client.timeout.read}s",
                backend=self.name,
                retryable=True,
            ) from None
        except httpx.HTTPError as exc:
            raise BackendError(
                f"hosted model unreachable ({type(exc).__name__})",
                backend=self.name,
                retryable=True,
                detail=str(exc),
            ) from None
        latency = time.perf_counter() - started

        if response.status_code >= 400:
            raise BackendError(
                f"hosted model returned HTTP {response.status_code}",
                backend=self.name,
                status_code=response.status_code,
                retryable=response.status_code >= 500 or response.status_code == 429,
                detail=response.text[:400],
            )

        data = response.json()
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise BackendError("malformed chat completion response", backend=self.name, retryable=False) from None

        usage = data.get("usage") or {}
        return GenerationResult(
            text=text,
            model=data.get("model", self.model),
            backend=self.name,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            latency_s=latency,
            meta=_trim(data),
        )


def build_backend(settings) -> Backend:
    """Create the backend named by the configuration."""
    if settings.backend == "ollama":
        return OllamaBackend(
            base_url=settings.base_url,
            model=settings.model,
            timeout_s=settings.timeout_s,
        )
    if settings.backend == "openai":
        assert settings.api_key is not None  # guaranteed by Settings validation
        return OpenAICompatibleBackend(
            base_url=settings.base_url,
            model=settings.model,
            api_key=settings.api_key.get_secret_value(),
            timeout_s=settings.timeout_s,
        )
    raise BackendError(f"unknown backend {settings.backend!r}", retryable=False)  # pragma: no cover
