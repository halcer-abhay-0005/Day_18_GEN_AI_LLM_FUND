"""FastAPI surface: tickets (status-code exercise) + generation (LLM exercise).

Status-code contract, and why each code is what it is:

=====================  ==========================================================
201 Created            ``POST /tickets`` and ``POST /tickets/import`` created a row
200 OK                 reads and successful generation
400 Bad Request        ``SchemaError``: valid JSON, wrong domain data (Day 3 rule)
404 Not Found          ``GET /tickets/{id}`` for an id that does not exist
422 Unprocessable      the body does not match the declared Pydantic model
502 Bad Gateway        the model server failed or was unreachable
500 Internal Error     a bug; generic body + request id, traceback only in logs
=====================  ==========================================================

The 500 handler is the answer to the check question: a raw traceback tells an
attacker your file paths, library versions, SQL, and sometimes secrets from
local variables. It also leaks internals to every user and is not a stable
contract. Log the traceback with a request id; return the id.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from itertools import count
from typing import Any, Literal

from fastapi import Body, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .errors import BackendError, NotFoundError, SchemaError
from .wrapper import InferenceWrapper

logger = logging.getLogger("llm_lab.api")

TICKET_FIELDS = {"title", "description", "priority"}
PRIORITIES = {"low", "medium", "high"}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=120, examples=["VPN drops every hour"])
    description: str = Field(min_length=1, max_length=2000)
    priority: Literal["low", "medium", "high"] = "medium"
    reporter_email: str | None = Field(
        default=None,
        pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
        max_length=254,
    )


class TicketOut(BaseModel):
    id: str
    title: str
    description: str
    priority: str
    status: str
    reporter_email: str | None
    created_at: str


class GenerateIn(BaseModel):
    """Loose on purpose: range checks live in ``GenerationParams`` → 400."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=20_000)
    system: str | None = Field(default=None, max_length=4_000)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    seed: int | None = None


class GenerateOut(BaseModel):
    text: str
    model: str
    backend: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    latency_s: float
    cost_usd: float
    run_id: str


# ---------------------------------------------------------------------------
# In-memory store (the exercise is about HTTP, not persistence)
# ---------------------------------------------------------------------------
class TicketStore:
    def __init__(self) -> None:
        self._items: dict[str, dict[str, Any]] = {}
        self._ids = count(1)
        self._lock = threading.Lock()

    def create(self, title: str, description: str, priority: str, reporter_email: str | None = None) -> dict[str, Any]:
        with self._lock:
            ticket_id = f"TCK-{next(self._ids):04d}"
            ticket = {
                "id": ticket_id,
                "title": title,
                "description": description,
                "priority": priority,
                "status": "open",
                "reporter_email": reporter_email,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self._items[ticket_id] = ticket
            return ticket

    def get(self, ticket_id: str) -> dict[str, Any]:
        ticket = self._items.get(ticket_id)
        if ticket is None:
            raise NotFoundError(f"ticket {ticket_id!r} does not exist", resource="ticket", identifier=ticket_id)
        return ticket

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._items.values())[:limit]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._ids = count(1)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def create_app(
    settings: Settings | None = None,
    wrapper: InferenceWrapper | None = None,
    store: TicketStore | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    wrapper = wrapper or InferenceWrapper(settings)

    app = FastAPI(
        title="Day 18 — LLM inference lab API",
        version="1.0.0",
        description="Ticket status-code exercise plus a validated generation endpoint.",
    )
    app.state.settings = settings
    app.state.wrapper = wrapper
    app.state.store = store or TicketStore()

    # ------------------------------------------------------------ middleware
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # The 500 handler logs the traceback with the same request id; do not
            # log it twice. Re-raise so Starlette's error middleware can answer.
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %s (%.1f ms) request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    # ------------------------------------------------------------- handlers
    @app.exception_handler(SchemaError)
    async def schema_error_handler(request: Request, exc: SchemaError) -> JSONResponse:
        logger.info("schema error request_id=%s: %s", getattr(request.state, "request_id", "?"), exc.message)
        return JSONResponse(status_code=400, content={**exc.to_dict(), "request_id": getattr(request.state, "request_id", None)})

    @app.exception_handler(NotFoundError)
    async def not_found_handler(request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={**exc.to_dict(), "request_id": getattr(request.state, "request_id", None)})

    @app.exception_handler(BackendError)
    async def backend_error_handler(request: Request, exc: BackendError) -> JSONResponse:
        logger.warning("backend error request_id=%s: %s", getattr(request.state, "request_id", "?"), exc.message)
        return JSONResponse(
            status_code=502,
            content={**exc.to_dict(), "request_id": getattr(request.state, "request_id", None)},
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        """Keep one error shape, including for framework 404/405 responses."""
        slug = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": slug,
                "message": str(exc.detail),
                "request_id": getattr(request.state, "request_id", None),
            },
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        detail = [
            {"loc": list(err.get("loc", [])), "msg": err.get("msg"), "type": err.get("type")}
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "message": "request body does not match the schema",
                "detail": detail,
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception("internal error request_id=%s", request_id)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "message": "An internal error occurred. Quote the request id when contacting support.",
                "request_id": request_id,
            },
        )

    # ------------------------------------------------------------ endpoints
    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        current: Settings = request.app.state.settings
        return {
            "status": "ok",
            "backend": current.backend,
            "model": current.model,
            "api_key_configured": current.api_key is not None,
            "generation_defaults": current.generation_defaults(),
        }

    @app.get("/settings")
    def get_settings(request: Request) -> dict[str, Any]:
        return request.app.state.settings.redacted()

    @app.post("/tickets", status_code=201, response_model=TicketOut)
    def create_ticket(ticket: TicketIn, request: Request, response: Response) -> dict[str, Any]:
        created = request.app.state.store.create(
            title=ticket.title,
            description=ticket.description,
            priority=ticket.priority,
            reporter_email=ticket.reporter_email,
        )
        response.headers["Location"] = f"/tickets/{created['id']}"
        return created

    @app.get("/tickets", response_model=list[TicketOut])
    def list_tickets(request: Request, limit: int = Query(default=50, ge=1, le=100)) -> list[dict[str, Any]]:
        return request.app.state.store.list(limit=limit)

    @app.get("/tickets/{ticket_id}", response_model=TicketOut)
    def get_ticket(ticket_id: str, request: Request) -> dict[str, Any]:
        return request.app.state.store.get(ticket_id)

    @app.post("/tickets/import", status_code=201, response_model=TicketOut)
    def import_ticket(request: Request, response: Response, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Raw-body import that validates against the *domain* schema.

        Missing/unknown fields raise ``SchemaError`` → 400, which is the Day 3
        behaviour: a CSV with the wrong columns is a bad request, not a crash.
        """
        missing = TICKET_FIELDS - payload.keys()
        unknown = payload.keys() - TICKET_FIELDS
        if missing or unknown:
            raise SchemaError(
                "ticket payload does not match the expected schema",
                field="ticket",
                details={
                    "missing": sorted(missing),
                    "unexpected": sorted(unknown),
                    "expected": sorted(TICKET_FIELDS),
                },
            )
        title, description, priority = payload["title"], payload["description"], payload["priority"]
        if not isinstance(title, str) or len(title.strip()) < 3:
            raise SchemaError("title must be a string of at least 3 characters", field="title")
        if not isinstance(description, str) or not description.strip():
            raise SchemaError("description must be a non-empty string", field="description")
        if priority not in PRIORITIES:
            raise SchemaError(
                f"priority must be one of {sorted(PRIORITIES)}", field="priority", details={"got": priority}
            )
        created = request.app.state.store.create(
            title=title.strip(), description=description.strip(), priority=priority
        )
        response.headers["Location"] = f"/tickets/{created['id']}"
        return created

    @app.post("/generate", response_model=GenerateOut)
    def generate(body: GenerateIn, request: Request) -> dict[str, Any]:
        overrides = {
            key: value
            for key, value in body.model_dump(exclude_none=True).items()
            if key not in {"prompt", "system"}
        }
        run = request.app.state.wrapper.generate(body.prompt, system=body.system, **overrides)
        return {
            "text": run.text,
            "model": run.result.model,
            "backend": run.result.backend,
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            "finish_reason": run.result.finish_reason,
            "latency_s": round(run.latency_s, 3),
            "cost_usd": run.cost_usd,
            "run_id": run.record["run_id"],
        }

    @app.get("/demo/boom")
    def boom() -> None:
        """Deliberate failure so the 500 handler can be observed in a smoke test."""
        raise RuntimeError("synthetic failure: db password=not-a-real-secret path=/srv/app/db.py")

    return app


app = create_app()
