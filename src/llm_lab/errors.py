"""Exception hierarchy for the inference wrapper and the FastAPI app.

``SchemaError`` is this project's version of Day 3's
``data_toolkit.exceptions.SchemaValidationError``: the payload is valid JSON
but does not satisfy the *domain* schema (a missing column then, a missing
ticket field or an impossible token budget now). The API maps it to HTTP 400,
while Pydantic's own request-model failures stay 422. That split is the whole
point of the FastAPI exercise: 400 means "your data is wrong", 422 means
"your JSON does not match the declared request model".
"""

from __future__ import annotations

from typing import Any


class LLMLabError(Exception):
    """Base class for every error this project raises on purpose."""


class ConfigError(LLMLabError):
    """Environment or configuration is missing, unknown or out of range."""


class SchemaError(LLMLabError):
    """Domain-level schema violation (Day 3 ``SchemaValidationError`` analogue)."""

    def __init__(
        self,
        message: str,
        *,
        field: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": "schema_error", "message": self.message}
        if self.field is not None:
            payload["field"] = self.field
        if self.details:
            payload["details"] = self.details
        return payload


class NotFoundError(LLMLabError):
    """A resource the client named does not exist."""

    def __init__(self, message: str, *, resource: str | None = None, identifier: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.resource = resource
        self.identifier = identifier

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": "not_found", "message": self.message}
        if self.resource is not None:
            payload["resource"] = self.resource
        if self.identifier is not None:
            payload["id"] = self.identifier
        return payload


class BackendError(LLMLabError):
    """The model server failed, timed out or returned an unusable response."""

    def __init__(
        self,
        message: str,
        *,
        backend: str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.backend = backend
        self.status_code = status_code
        self.retryable = retryable
        self.detail = detail

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": "backend_error",
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.backend is not None:
            payload["backend"] = self.backend
        if self.status_code is not None:
            payload["upstream_status"] = self.status_code
        return payload
