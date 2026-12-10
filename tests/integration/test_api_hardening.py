"""Integration tests for API-key auth, CORS configuration and the audit endpoint."""

from __future__ import annotations

from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from ai.config import Settings
from ai.inference.fall_detector import EventStatus
from backend.main import create_app

pytestmark = pytest.mark.integration

KEY = "test-secret-key-123"


class _PoseUnavailable:
    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("MediaPipe is not available in this test")

    def close(self) -> None:  # pragma: no cover - never constructed
        pass


def _client(settings: Settings, monkeypatch) -> TestClient:
    import ai.inference.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "PoseEstimator", _PoseUnavailable)
    return TestClient(create_app(settings))


@pytest.fixture
def secured(settings: Settings, monkeypatch) -> Iterator[TestClient]:
    settings.api_key = KEY
    settings.cors_origins = ["https://dashboard.example"]
    with _client(settings, monkeypatch) as client:
        yield client


@pytest.fixture
def open_client(settings: Settings, monkeypatch) -> Iterator[TestClient]:
    settings.api_key = ""
    with _client(settings, monkeypatch) as client:
        yield client


# --------------------------------------------------------------------------- #
# authentication
# --------------------------------------------------------------------------- #
def test_health_and_index_stay_public(secured: TestClient):
    assert secured.get("/health").status_code == 200
    assert secured.get("/").status_code == 200
    assert secured.get("/openapi.json").status_code == 200


def test_protected_endpoint_rejects_a_missing_key(secured: TestClient):
    response = secured.get("/status")
    assert response.status_code == 401
    assert "X-API-Key" in response.json()["detail"]


def test_protected_endpoint_rejects_a_wrong_key(secured: TestClient):
    response = secured.get("/status", headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_protected_endpoint_accepts_the_correct_key(secured: TestClient):
    response = secured.get("/status", headers={"X-API-Key": KEY})
    assert response.status_code == 200
    assert response.json()["system"] == "online"


def test_predict_requires_the_key(secured: TestClient):
    assert secured.post("/predict", json={}).status_code == 401
    assert secured.post("/predict", json={}, headers={"X-API-Key": KEY}).status_code in (200, 409)


def test_auth_is_disabled_when_the_key_is_empty(open_client: TestClient):
    assert open_client.get("/status").status_code == 200
    assert open_client.get("/").json()["auth_required"] is False


def test_index_reports_that_auth_is_required(secured: TestClient):
    assert secured.get("/").json()["auth_required"] is True


def test_cors_preflight_is_not_blocked_by_auth(secured: TestClient):
    response = secured.options(
        "/events",
        headers={
            "Origin": "https://dashboard.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://dashboard.example"


# --------------------------------------------------------------------------- #
# CORS configuration
# --------------------------------------------------------------------------- #
def test_cors_uses_the_configured_origin(secured: TestClient):
    response = secured.get(
        "/health", headers={"Origin": "https://dashboard.example"}
    )
    assert response.headers["access-control-allow-origin"] == "https://dashboard.example"


def test_cors_does_not_echo_an_unlisted_origin(secured: TestClient):
    response = secured.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


# --------------------------------------------------------------------------- #
# audit endpoint
# --------------------------------------------------------------------------- #
def test_audit_endpoint_records_status_transitions(secured: TestClient, make_event):
    service = secured.app.state.service
    service.repository.add(make_event("evt_audit"))
    headers = {"X-API-Key": KEY}

    patch = secured.patch(
        "/events/evt_audit",
        json={"status": "acknowledged", "note": "verified by operator"},
        headers=headers,
    )
    assert patch.status_code == 200
    assert patch.json()["status"] == "acknowledged"
    assert patch.json()["updated_at"]

    audit = secured.get("/events/evt_audit/audit", headers=headers)
    assert audit.status_code == 200
    body = audit.json()
    assert body["event_id"] == "evt_audit"
    assert body["total"] == 1
    assert body["entries"][0]["old_status"] == "detected"
    assert body["entries"][0]["new_status"] == "acknowledged"
    assert body["entries"][0]["note"] == "verified by operator"


def test_audit_endpoint_404s_for_an_unknown_event(secured: TestClient):
    response = secured.get("/events/nope/audit", headers={"X-API-Key": KEY})
    assert response.status_code == 404


def test_audit_endpoint_is_protected(secured: TestClient, make_event):
    secured.app.state.service.repository.add(make_event("evt_audit"))
    assert secured.get("/events/evt_audit/audit").status_code == 401


def test_status_update_still_works_without_an_explicit_note(
    open_client: TestClient, make_event
):
    open_client.app.state.service.repository.add(make_event("evt_plain"))
    response = open_client.patch("/events/evt_plain", json={"status": "false_positive"})
    assert response.status_code == 200
    entries = open_client.get("/events/evt_plain/audit").json()["entries"]
    assert entries[0]["new_status"] == "false_positive"
