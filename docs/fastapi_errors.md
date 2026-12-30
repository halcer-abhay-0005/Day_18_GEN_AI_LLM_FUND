# FastAPI track, part 4 — errors and status codes

## The contract this app implements

| code | when | body shape | example endpoint |
|---|---|---|---|
| 200 | read or successful generation | resource / result | `GET /tickets/TCK-0001`, `POST /generate` |
| 201 | a resource was created | created resource + `Location` header | `POST /tickets`, `POST /tickets/import` |
| 400 | JSON is valid but the **domain** says no (`SchemaError`) | `{error, message, field?, details?}` | `POST /tickets/import`, `POST /generate` |
| 404 | the named resource does not exist | `{error:"not_found", message, resource, id}` | `GET /tickets/TCK-9999` |
| 422 | the body does not match the Pydantic request model | `{error:"validation_error", detail:[{loc,msg,type}]}` | `POST /tickets` with a missing field |
| 500 | a bug | `{error:"internal_error", message, request_id}` | `GET /demo/boom` |
| 502 | the model server failed | `{error:"backend_error", message, retryable}` | any endpoint when Ollama is down |

## Why 400 and 422 are different here

FastAPI raises `RequestValidationError` (422) before your code runs when the
JSON cannot be coerced into the declared model: missing field, wrong type,
failed `Field` constraint, extra key with `extra="forbid"`.

`SchemaError` is raised **by the domain code**, after parsing, when the data is
well-formed JSON but wrong for the business: a ticket import missing
`description`, an unknown `priority`, a `max_tokens` outside the model's range,
an empty prompt. Day 3 used the same distinction for CSV columns; the handler
is the same idea.

```
POST /tickets   {"title": "ab"}                       → 422  (model violation)
POST /tickets/import {"title":"x","priority":"high"}   → 400  (domain violation)
```

## The handlers

```python
@app.exception_handler(SchemaError)
async def schema_error_handler(request, exc):
    return JSONResponse(400, {**exc.to_dict(), "request_id": request_id(request)})

@app.exception_handler(NotFoundError)
async def not_found_handler(request, exc):
    return JSONResponse(404, {**exc.to_dict(), "request_id": request_id(request)})

@app.exception_handler(RequestValidationError)
async def validation_handler(request, exc):
    return JSONResponse(422, {"error": "validation_error",
                              "detail": [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]}
                                         for e in exc.errors()],
                              "request_id": request_id(request)})

@app.exception_handler(Exception)
async def unhandled_handler(request, exc):
    logger.exception("internal error request_id=%s", request_id(request))
    return JSONResponse(500, {"error": "internal_error",
                              "message": "An internal error occurred. Quote the request id ...",
                              "request_id": request_id(request)})
```

The request id is generated (or taken from `X-Request-ID`) in middleware, put on
`request.state`, echoed in the `X-Request-ID` response header, and included in
every error body. That is what makes the log searchable without leaking the log.

## Check question: why should an API never return a raw Python traceback?

1. **Reconnaissance.** A traceback names the framework, its version, your
   modules, file paths and function names. That is a map for choosing exploits
   and for matching known CVEs.
2. **Data leakage.** Local variables are printed in some handlers and in
   debuggers; those can include tokens, connection strings, personal data or
   the model API key.
3. **Not a contract.** Stack traces change with every refactor, so any client
   that parses them is broken by an upgrade; an error `code` and a `request_id`
   are stable.
4. **Noise for the user.** The user cannot act on `KeyError: 'description'` at
   `service.py:88`; they can act on "description is required".
5. **Security posture.** Revealing that you run a specific Python/Starlette
   version tells an attacker which exploits are worth trying.

So: log the full traceback server-side with the request id, return a generic
body with that id. `GET /demo/boom` raises on purpose and the smoke test asserts
that `Traceback`, `db.py`, `synthetic failure` and the fake password never
appear in the response (`results/api_smoke.md`). The server-side traceback, with
the same request id, is excerpted in `results/api_server_log_excerpt.txt`; the
full log stays out of git. (Starlette's `ServerErrorMiddleware` re-raises after
the handler, so uvicorn also logs the exception — the application log line is
the one carrying the request id.)

## What the smoke test proves

`scripts/api_smoke.py` runs against a real uvicorn process and records 18
request/response pairs, including:

- 201 with a `Location` header,
- 404 for an unknown ticket,
- 422 for a missing field, an extra field, a short title, a bad email,
- 400 for a domain schema error and for an out-of-range generation parameter,
- 502 when the model server fails (asserted in the unit tests with a fake backend),
- 500 with a generic body and a matching `X-Request-ID`,
- 404 for an unknown route in the same shape as the ticket 404.

## Limitations of this API

- In-memory ticket store: a restart loses data, and multiple workers would each
  have their own copy.
- No authentication, authorisation or rate limiting.
- Synchronous endpoints call the model in a threadpool; a slow model can still
  exhaust the pool under load.
- `POST /demo/boom` exists only to demonstrate the 500 handler and should not be
  deployed.
