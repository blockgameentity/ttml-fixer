"""Offline R8 public-mode authentication and proxy-safety tests."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import ttml_fixer.services.submission as submission
from ttml_fixer.main import (
    BodyLimitMiddleware,
    _trusted_forwarded_client,
    app,
    public_instance_configuration,
)
from ttml_fixer.routes import cancel_job
from ttml_fixer.services.admission import RequestRateLimitError
from ttml_fixer.services.api_tokens import TokenStore
from ttml_fixer.services.artifact_store import ArtifactStore
from ttml_fixer.services.job_store import JobStore
from ttml_fixer.services.submission import SubmissionService


def test_public_mode_requires_explicit_cors_and_active_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("TTML_FIXER_PUBLIC_INSTANCE", "true")
    monkeypatch.setenv("TTML_FIXER_API_TOKEN_DB", str(tmp_path / "tokens.sqlite3"))
    monkeypatch.setenv("TTML_FIXER_CORS_ORIGINS", "*")
    with pytest.raises(RuntimeError, match="explicit non-wildcard"):
        public_instance_configuration()

    monkeypatch.setenv("TTML_FIXER_CORS_ORIGINS", "https://sync.example")
    with pytest.raises(RuntimeError, match="at least one active API token"):
        public_instance_configuration(check_tokens=True)

    TokenStore(tmp_path / "tokens.sqlite3").provision("alice")
    config = public_instance_configuration(check_tokens=True)
    assert config["enabled"] is True
    assert config["cors_origins"] == ["https://sync.example"]


def test_public_bearer_identity_overrides_forged_principal_header(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TTML_FIXER_PUBLIC_INSTANCE", "true")
    monkeypatch.setenv("TTML_FIXER_API_TOKEN_DB", str(tmp_path / "tokens.sqlite3"))
    monkeypatch.setenv("TTML_FIXER_CORS_ORIGINS", "https://sync.example")
    token = TokenStore(tmp_path / "tokens.sqlite3").provision("alice").token
    observed: list[str | None] = []

    class FakeService:
        async def check_surface_rate(self, _principal, _surface):
            return None

        async def get_view(self, _job_id, principal):
            observed.append(principal)
            return None

    monkeypatch.setattr(submission, "get_service", lambda: FakeService())
    client = TestClient(app)
    unauthenticated = client.get(
        "/api/status/no-job",
        headers={"x-ttml-fixer-principal": "victim"},
    )
    assert unauthenticated.status_code == 401

    response = client.get(
        "/api/status/no-job",
        headers={
            "Authorization": f"Bearer {token}",
            "x-ttml-fixer-principal": "victim",
        },
    )
    assert response.status_code == 404
    assert observed == ["alice"]
    assert token not in response.text
    assert response.headers.get("access-control-allow-credentials") is None


def test_feedback_body_limit_applies_before_json_parsing():
    async def run():
        called = False
        messages = []

        async def app(scope, receive, send):
            nonlocal called
            called = True

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(message):
            messages.append(message)

        middleware = BodyLimitMiddleware(app, max_body_bytes=1_000_000)
        await middleware(
            {
                "type": "http",
                "path": "/api/feedback",
                "headers": [(b"content-length", b"65537")],
            },
            receive,
            send,
        )
        assert not called
        assert messages[0]["status"] == 413

    asyncio.run(run())


def test_api_liveness_is_independent_from_worker_readiness(monkeypatch):
    monkeypatch.setattr(
        "ttml_fixer.main.resolve_settings",
        lambda: SimpleNamespace(execution_mode="worker"),
    )
    monkeypatch.setattr(
        "ttml_fixer.config.read_worker_state",
        lambda: {"state": "offline", "memory_safe": False, "disk_safe": False},
    )
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503

    monkeypatch.setattr(
        "ttml_fixer.config.read_worker_state",
        lambda: {"state": "ready", "memory_safe": True, "disk_safe": True},
    )
    assert client.get("/ready").status_code == 200


def test_metrics_are_aggregate_and_do_not_expose_request_identifiers(monkeypatch):
    from ttml_fixer.metrics import increment

    class FakeStore:
        def counts(self):
            return {"jobs": {"completed": 1}, "work_items": {"done": 1}}

        def queue_metrics(self):
            return {"depth": 0, "oldest_age_s": 0.0}

    class FakeArtifacts:
        def stats(self):
            return SimpleNamespace(
                bytes=12, count=1, reserved_bytes=0, reservations=0
            )

    class FakeService:
        store = FakeStore()
        artifacts = FakeArtifacts()

    monkeypatch.setattr(submission, "get_service", lambda: FakeService())
    increment("request_rejections_total")
    client = TestClient(app)
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["queue"]["depth"] == 0
    assert body["storage"]["spool_bytes"] == 12
    assert "request_rejections_total" in body["process_local"]["counters"]
    assert "owner" not in response.text
    assert "recording_id" not in response.text
    assert "token" not in response.text.casefold()


def test_forwarded_address_is_used_only_from_configured_proxy():
    headers = {"x-forwarded-for": "203.0.113.8, 10.0.0.4"}
    trusted = ["10.0.0.0/8"]
    assert _trusted_forwarded_client(
        {"client": ("198.51.100.2", 4000)}, headers, trusted
    ) == ("198.51.100.2", 4000)
    assert _trusted_forwarded_client(
        {"client": ("10.0.0.2", 4000)}, headers, trusted
    ) == ("203.0.113.8", 4000)


def test_cancel_endpoint_detaches_only_the_authenticated_owner(monkeypatch):
    observed = []

    class FakeStore:
        def cancel_job(self, job_id, owner):
            observed.append((job_id, owner))
            return True

    class FakeService:
        store = FakeStore()

        async def check_surface_rate(self, _principal, _surface):
            return None

        async def get_view(self, _job_id, _principal):
            return SimpleNamespace(
                job=SimpleNamespace(status="queued", terminal_reason=None)
            )

    monkeypatch.setattr(submission, "get_service", lambda: FakeService())
    response = asyncio.run(cancel_job("job-1", principal="alice"))
    assert observed == [("job-1", "alice")]
    assert response == {
        "id": "job-1",
        "cancelled": True,
        "status": "failed",
        "terminal_reason": "cancelled_by_owner",
    }


def test_poll_rate_limit_is_durable_and_fake_clock_controlled(tmp_path, monkeypatch):
    now = [1000.0]
    store = JobStore(str(tmp_path / "jobs.sqlite3"), clock=lambda: now[0])
    artifacts = ArtifactStore(
        tmp_path / "spool", spool_max_bytes=1_000_000, disk_reserve_bytes=0
    )
    service = SubmissionService(
        store, artifacts, settings=SimpleNamespace(execution_mode="in_process")
    )
    monkeypatch.setenv("TTML_FIXER_POLL_RATE_LIMIT_PER_MINUTE", "1")
    try:
        asyncio.run(service.check_surface_rate("alice", "poll"))
        with pytest.raises(RequestRateLimitError):
            asyncio.run(service.check_surface_rate("alice", "poll"))
        now[0] += 61
        asyncio.run(service.check_surface_rate("alice", "poll"))
    finally:
        service.close()
        store.close()
