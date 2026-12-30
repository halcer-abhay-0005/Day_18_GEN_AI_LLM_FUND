"""The HTTP contract: 201, 400, 404, 422, 500 and 502, asserted from outside."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llm_lab.api import TicketStore, create_app
from llm_lab.config import Settings
from llm_lab.errors import BackendError
from llm_lab.wrapper import InferenceWrapper

from conftest import FakeBackend


def build_client(tmp_path: Path, backend: FakeBackend | None = None) -> TestClient:
    settings = Settings(log_path=str(tmp_path / "runs.jsonl"))
    wrapper = InferenceWrapper(
        settings,
        backend=backend or FakeBackend(text="pong", prompt_tokens=5, completion_tokens=1),
        retry_sleep=0.0,
        log_path=tmp_path / "runs.jsonl",
    )
    app = create_app(settings, wrapper=wrapper, store=TicketStore())
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return build_client(tmp_path)


TICKET = {"title": "VPN drops every hour", "description": "Drops after 55 minutes.", "priority": "high"}


def test_health_is_ok_and_hides_credentials(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["api_key_configured"] is False
    assert "api_key" not in body


def test_create_ticket_returns_201_with_location(client: TestClient):
    response = client.post("/tickets", json=TICKET)
    assert response.status_code == 201
    body = response.json()
    assert body["id"] == "TCK-0001"
    assert body["status"] == "open"
    assert response.headers["location"] == "/tickets/TCK-0001"


def test_get_ticket_200(client: TestClient):
    client.post("/tickets", json=TICKET)
    response = client.get("/tickets/TCK-0001")
    assert response.status_code == 200
    assert response.json()["title"] == TICKET["title"]


def test_unknown_ticket_is_404_with_a_stable_shape(client: TestClient):
    response = client.get("/tickets/TCK-9999")
    assert response.status_code == 404
    body = response.json()
    assert body["error"] == "not_found"
    assert body["resource"] == "ticket"
    assert body["id"] == "TCK-9999"
    assert body["request_id"]


@pytest.mark.parametrize(
    "payload",
    [
        {"title": "Printer offline"},
        {"title": "Printer offline", "description": "x", "priority": "urgent"},
        {"title": "ab", "description": "x"},
        {**TICKET, "severity": "urgent"},
        {"title": "Printer offline", "description": "x", "reporter_email": "not-an-email"},
    ],
)
def test_request_model_violations_are_422(client: TestClient, payload: dict):
    response = client.post("/tickets", json=payload)
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_import_missing_field_is_400_not_422(client: TestClient):
    response = client.post("/tickets/import", json={"title": "Printer offline", "priority": "high"})
    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "schema_error"
    assert body["details"]["missing"] == ["description"]


def test_import_bad_priority_is_400(client: TestClient):
    response = client.post(
        "/tickets/import", json={"title": "Printer offline", "description": "queue stuck", "priority": "urgent"}
    )
    assert response.status_code == 400
    assert response.json()["field"] == "priority"


def test_import_valid_is_201(client: TestClient):
    response = client.post(
        "/tickets/import", json={"title": "Printer offline", "description": "queue stuck", "priority": "low"}
    )
    assert response.status_code == 201
    assert response.json()["id"].startswith("TCK-")


def test_generate_200_returns_telemetry(client: TestClient):
    response = client.post("/generate", json={"prompt": "Reply with pong", "max_tokens": 8})
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "pong"
    assert body["completion_tokens"] == 1
    assert body["finish_reason"] == "stop"
    assert body["run_id"]
    assert body["cost_usd"] == 0.0


def test_generate_whitespace_prompt_is_400(client: TestClient):
    response = client.post("/generate", json={"prompt": "   "})
    assert response.status_code == 400
    assert response.json()["error"] == "schema_error"


def test_generate_out_of_range_param_is_400(client: TestClient):
    response = client.post("/generate", json={"prompt": "ping", "max_tokens": 0})
    assert response.status_code == 400
    assert "max_tokens" in response.json()["message"]


def test_generate_wrong_type_is_422(client: TestClient):
    response = client.post("/generate", json={"prompt": "ping", "temperature": "hot"})
    assert response.status_code == 422


def test_generate_unknown_field_is_422(client: TestClient):
    response = client.post("/generate", json={"prompt": "ping", "topp": 0.5})
    assert response.status_code == 422


def test_backend_failure_is_502(tmp_path: Path):
    backend = FakeBackend(error=BackendError("model crashed", retryable=False, status_code=503))
    client = build_client(tmp_path, backend)
    response = client.post("/generate", json={"prompt": "ping"})
    assert response.status_code == 502
    assert response.json()["error"] == "backend_error"


def test_internal_error_is_500_and_leaks_nothing(client: TestClient):
    response = client.get("/demo/boom")
    assert response.status_code == 500
    body = response.json()
    assert body["error"] == "internal_error"
    assert body["request_id"]
    assert response.headers["x-request-id"] == body["request_id"]
    text = response.text
    for leaked in ("Traceback", "db.py", "synthetic failure", "not-a-real-secret", "RuntimeError"):
        assert leaked not in text


def test_request_id_is_echoed_and_reused(client: TestClient):
    response = client.get("/health", headers={"x-request-id": "abc123def456"})
    assert response.headers["x-request-id"] == "abc123def456"


def test_unknown_route_uses_the_same_error_shape(client: TestClient):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"
    assert response.json()["request_id"]


def test_list_limit_is_validated(client: TestClient):
    assert client.get("/tickets?limit=0").status_code == 422
    assert client.get("/tickets?limit=101").status_code == 422
    assert client.get("/tickets?limit=5").status_code == 200


def test_settings_endpoint_never_returns_a_key(client: TestClient):
    body = client.get("/settings").json()
    assert body["api_key"] is None
    assert "secret" not in client.get("/settings").text.lower()
