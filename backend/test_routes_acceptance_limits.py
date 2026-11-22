"""R3 rate-limit/quota + multipart spool-abuse battery (roadmap §4.3, §5 R3).

Deliverable R3.2/acceptance coverage against the admission API and the HTTP
layer:

* per-principal bound (3 queued-or-running) with the documented 429 shape;
* global bounds: 100 queued unique work and 1000 active subscriber metadata;
* deduplication is not a quota bypass (subscribers are counted);
* atomic quota races: parallel admission never overshoots the bound;
* 429/503 + ``Retry-After`` shapes and 413 payload shapes;
* anonymous/crafted-principal rules stay bounded (R8 groundwork);
* multipart spool abuse: chunked streaming byte caps fire before the full
  body is spooled, declared-vs-actual size mismatch handling, and the
  structured 413 on the upload route.

Offline and deterministic (``test_support`` fakes + egress-blocking guard).
One strict xfail documents a known ``main.py``/FastAPI interaction gap that
was reported to r3-core (see the marker).
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # noqa: E402

from test_submission import (  # noqa: E402  (shared fakes)
    DownloadFake,
    FakeSettings,
    PipelineFake,
    _build,
    _wav_bytes,
)
from test_support import clock as clock_mod  # noqa: E402
from test_support import fakes  # noqa: E402
from test_support.guard import (  # noqa: E402
    NetworkAccessViolation,
    guard_offline,
)
from ttml_fixer import routes  # noqa: E402
from ttml_fixer.main import BodyLimitMiddleware  # noqa: E402
from ttml_fixer.services import admission as admission_mod  # noqa: E402
from ttml_fixer.services import job_store, submission  # noqa: E402


def _network_violation(*_args: Any, **_kwargs: Any) -> None:
    raise NetworkAccessViolation(
        "network access attempted inside an offline-guarded test"
    )


#: Loopback-only egress: Windows event-loop self-pipes are loopback
#: ``socketpair`` connections; external egress stays blocked (see
#: ``test_routes_acceptance``).
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _loopback_only(bound: Any) -> Any:
    def guarded(self: Any, address: Any, *args: Any, **kwargs: Any) -> Any:
        host = address[0] if isinstance(address, tuple) and address else address
        if isinstance(host, str) and host in _LOOPBACK_HOSTS:
            return bound(self, address, *args, **kwargs)
        _network_violation()

    return guarded


@pytest.fixture()
def offline_guard() -> Iterator[None]:
    """Offline guard: import/weight blocking plus loopback-only egress."""
    patches = [
        (socket.socket, "connect", _loopback_only(socket.socket.connect)),
        (socket.socket, "connect_ex", _loopback_only(socket.socket.connect_ex)),
        (socket.socket, "sendto", _loopback_only(socket.socket.sendto)),
        (socket, "create_connection", _network_violation),
        (socket, "getaddrinfo", _network_violation),
        (urllib.request, "urlopen", _network_violation),
    ]
    saved: list[tuple[object, str, object]] = []
    with guard_offline(block_network=False):
        for obj, name, replacement in patches:
            saved.append((obj, name, getattr(obj, name)))
            setattr(obj, name, replacement)
        try:
            yield
        finally:
            for obj, name, original in saved:
                setattr(obj, name, original)  # type: ignore[attr-defined]


_LOOP = asyncio.new_event_loop()


def run(coro: Any) -> Any:
    """Run ``coro`` on the shared offline-guard-safe loop (raw-ASGI tests)."""
    return _LOOP.run_until_complete(coro)


# ---------------------------------------------------------------------------
# Environment (real validation; scripted pipeline/download)
# ---------------------------------------------------------------------------


@pytest.fixture()
def clock() -> Any:
    return clock_mod.FakeClock(start=1000.0)


@pytest.fixture()
def env(tmp_path: Path, clock: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    settings = FakeSettings()
    store, artifacts, controller, service = _build(tmp_path, clock, settings)
    pipeline = PipelineFake()
    download = DownloadFake(tmp_path / "dl" / "track.wav")

    async def _cleanup(workdir: Any) -> None:
        return None

    monkeypatch.setattr(submission, "call_pipeline_process_audio", pipeline)
    monkeypatch.setattr(submission, "call_download_and_verify", download)
    monkeypatch.setattr(submission, "call_download_cleanup", _cleanup)
    submission.set_service(service)

    app = FastAPI()
    app.include_router(routes.router)

    ns = SimpleNamespace(
        clock=clock,
        settings=settings,
        store=store,
        artifacts=artifacts,
        controller=controller,
        service=service,
        pipeline=pipeline,
        download=download,
        app=app,
    )
    yield ns
    submission.reset_service()
    service.close()
    store.close()


def _headers(principal: str | None = None) -> dict[str, str]:
    if principal is None:
        return {}
    return {submission.PRINCIPAL_HEADER: principal}


def _upload(client: Any, label: str, principal: str | None = None) -> Any:
    return client.post(
        "/api/upload",
        files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
        data={"lyrics": label},
        headers=_headers(principal),
    )


def _wait_status(
    client: Any, job_id: str, principal: str | None, timeout: float = 15.0
) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        resp = client.get(f"/api/status/{job_id}", headers=_headers(principal))
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("completed", "failed"):
            return body
        if time.monotonic() > deadline:
            raise AssertionError(f"status never became terminal: {body}")
        time.sleep(0.02)


def _blocking_pipeline(env: Any) -> threading.Event:
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(
            gate,
            fakes.returns({"status": "completed", "ttml_content": "<ttml />"}),
        )
    )
    return gate


# ---------------------------------------------------------------------------
# Per-principal bound: 3 queued-or-running (429 shape)
# ---------------------------------------------------------------------------


def test_per_principal_cap_is_three_queued_or_running_http(
    env, offline_guard
):
    gate = _blocking_pipeline(env)
    with TestClient(env.app) as client:
        acked = [_upload(client, f"pp-{i}", "alice") for i in range(3)]
        assert [r.status_code for r in acked] == [200, 200, 200]
        rejected = _upload(client, "pp-3", "alice")
        assert rejected.status_code == 429
        body = rejected.json()
        assert set(body) == {"detail", "code", "retry_after_s"}
        assert body["code"] == "principal_quota_exceeded"
        assert isinstance(body["retry_after_s"], (int, float))
        assert body["retry_after_s"] > 0
        # Retry-After is an integer hint of at least one second.
        assert rejected.headers["Retry-After"] == str(
            max(1, int(float(body["retry_after_s"])))
        )
        # A different principal is unaffected by alice's full quota.
        resp_b = _upload(client, "pp-b", "bob")
        assert resp_b.status_code == 200
        gate.set()
        for resp in acked:
            _wait_status(client, resp.json()["id"], "alice")
        _wait_status(client, resp_b.json()["id"], "bob")


# ---------------------------------------------------------------------------
# Global bounds: 100 queued unique work, 1000 active subscribers
# ---------------------------------------------------------------------------


def test_global_queued_work_cap_is_one_hundred(env, offline_guard):
    for i in range(100):
        env.controller.admit(principal=f"p-{i}", work_key=f"wk-{i}", kind="search")
    with pytest.raises(admission_mod.QueueFullError) as exc:
        env.controller.admit(principal="p-late", work_key="wk-late", kind="search")
    assert exc.value.http_status == 503
    assert exc.value.code == "queue_full"
    assert exc.value.retry_after_s is not None
    assert set(exc.value.as_response()) == {"detail", "code", "retry_after_s"}
    assert env.store.counts()["totals"]["jobs"] == 100


def test_global_subscriber_cap_is_one_thousand(env, offline_guard):
    """1000 active subscriber/request metadata rows is the hard bound."""
    env.settings.max_queued_work = 400  # enough unique work for 334 principals
    admitted = 0
    rejected = 0
    for i in range(334):
        for _ in range(3):  # three duplicate requests join one work item
            try:
                env.controller.admit(
                    principal=f"p-{i}", work_key=f"wk-{i}", kind="search"
                )
                admitted += 1
            except admission_mod.SubscriberLimitError:
                rejected += 1
    assert admitted == 1000, "exactly the configured subscriber bound"
    assert rejected == 2
    assert env.store.counts()["totals"]["jobs"] == 1000
    with pytest.raises(admission_mod.SubscriberLimitError) as exc:
        env.controller.admit(principal="p-final", work_key="wk-final", kind="search")
    assert exc.value.http_status == 503
    assert exc.value.code == "subscriber_limit"


# ---------------------------------------------------------------------------
# Deduplication is not a quota bypass
# ---------------------------------------------------------------------------


def test_dedup_is_not_a_quota_bypass(env, offline_guard):
    env.settings.max_subscribers = 5
    # Alice's three identical requests deduplicate onto one work item but
    # still consume her per-principal quota as three subscribers.
    for _ in range(3):
        env.controller.admit(principal="alice", work_key="wk-a", kind="search")
    assert env.store.active_jobs("alice") == 3
    with pytest.raises(admission_mod.PrincipalBusyError):
        env.controller.admit(principal="alice", work_key="wk-a", kind="search")
    # Global subscriber metadata counts dedup joins too: bob's third request
    # would be subscriber #6 and is rejected by the subscriber bound while
    # his per-principal quota (2 of 3) would still allow it.
    env.controller.admit(principal="bob", work_key="wk-b", kind="search")
    env.controller.admit(principal="bob", work_key="wk-b", kind="search")
    with pytest.raises(admission_mod.SubscriberLimitError):
        env.controller.admit(principal="bob", work_key="wk-b", kind="search")
    assert env.store.counts()["totals"]["jobs"] == 5


# ---------------------------------------------------------------------------
# Atomic quota races
# ---------------------------------------------------------------------------


def test_parallel_admission_race_cannot_overshoot(env, offline_guard):
    def admit(i: int) -> Any:
        try:
            return env.controller.admit(
                principal="alice", work_key=f"race-{i}", kind="search"
            )
        except admission_mod.AdmissionError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(admit, range(10)))
    admitted = [r for r in results if isinstance(r, job_store.Admission)]
    rejected = [r for r in results if isinstance(r, admission_mod.PrincipalBusyError)]
    assert len(admitted) == 3, "atomic quota: never more than the bound"
    assert len(rejected) == 7
    assert all(r.http_status == 429 for r in rejected)
    assert env.store.active_jobs("alice") == 3


# ---------------------------------------------------------------------------
# 503 shapes + Retry-After
# ---------------------------------------------------------------------------


def test_subscriber_limit_http_shape_503(env, offline_guard):
    gate = _blocking_pipeline(env)
    env.settings.max_subscribers = 2
    with TestClient(env.app) as client:
        assert _upload(client, "s1", "alice").status_code == 200
        assert _upload(client, "s2", "bob").status_code == 200
        rejected = _upload(client, "s3", "carol")
        assert rejected.status_code == 503
        body = rejected.json()
        assert set(body) == {"detail", "code", "retry_after_s"}
        assert body["code"] == "subscriber_limit"
        assert rejected.headers["Retry-After"] == str(
            max(1, int(float(body["retry_after_s"])))
        )
        gate.set()


# ---------------------------------------------------------------------------
# Anonymous / crafted principals stay bounded (R8 groundwork)
# ---------------------------------------------------------------------------


def test_anonymous_and_crafted_principals_are_bounded(env, offline_guard):
    # One TestClient (one event loop) for the whole test: the submission
    # service's asyncio primitives bind to the portal loop on first use.
    with TestClient(env.app) as client:
        gate = _blocking_pipeline(env)
        # Anonymous callers share one bounded principal bucket.
        acked = [_upload(client, f"anon-{i}") for i in range(3)]
        assert [r.status_code for r in acked] == [200, 200, 200]
        assert _upload(client, "anon-3").status_code == 429
        gate.set()
        for resp in acked:
            _wait_status(client, resp.json()["id"], None)

        # Overlong headers truncate: two callers differing only past the
        # principal length bound share one quota bucket (no principal
        # minting).
        assert submission.MAX_PRINCIPAL_LENGTH == 128
        long_a = "a" * 128 + "x"
        long_b = "a" * 128 + "y"
        assert submission.normalize_principal(
            long_a
        ) == submission.normalize_principal(long_b)
        # Control characters are stripped from client-supplied principals.
        assert submission.normalize_principal("bo\x00b!!") == "bob!!"
        assert submission.normalize_principal(None) == "anonymous"
        assert submission.normalize_principal("   ") == "anonymous"
        assert len(submission.normalize_principal("q" * 500)) == 128

        gate2 = _blocking_pipeline(env)
        acked = [
            client.post(
                "/api/upload",
                files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
                data={"lyrics": f"craft-{i}"},
                headers={
                    submission.PRINCIPAL_HEADER: long_a if i % 2 else long_b
                },
            )
            for i in range(3)
        ]
        assert [r.status_code for r in acked] == [200, 200, 200]
        overflow = client.post(
            "/api/upload",
            files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
            data={"lyrics": "craft-3"},
            headers={submission.PRINCIPAL_HEADER: long_b},
        )
        assert overflow.status_code == 429
        gate2.set()
        for resp in acked:
            _wait_status(client, resp.json()["id"], long_a)


# ---------------------------------------------------------------------------
# Multipart spool-abuse: streaming byte caps and size mismatches
# ---------------------------------------------------------------------------


def _multipart_head() -> bytes:
    return (
        b"------B\r\n"
        b'Content-Disposition: form-data; name="file"; filename="song.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\n"
    )


def _stream_request(
    chunks: list[bytes],
    *,
    declare_length: int | None = None,
    max_body_bytes: int = 1000,
) -> tuple[list[dict], list[int]]:
    """Run one raw ASGI request; return (sent messages, pulled byte sizes)."""
    app = FastAPI()
    app.include_router(routes.router)
    app.add_middleware(BodyLimitMiddleware, max_body_bytes=max_body_bytes)

    queue = list(chunks)
    pulled: list[int] = []

    async def receive() -> dict:
        if queue:
            chunk = queue.pop(0)
            pulled.append(len(chunk))
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": bool(queue),
            }
        pulled.append(0)
        return {"type": "http.request", "body": b"", "more_body": False}

    sent: list[dict] = []

    async def send(message: dict) -> None:
        sent.append(message)

    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"multipart/form-data; boundary=----B")
    ]
    if declare_length is not None:
        headers.append((b"content-length", str(declare_length).encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/api/upload",
        "raw_path": b"/api/upload",
        "root_path": "",
        "scheme": "http",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    asgi_app: Any = app
    run(asgi_app(scope, receive, send))
    return sent, pulled


def _response_status(sent: list[dict]) -> int | None:
    for message in sent:
        if message["type"] == "http.response.start":
            return int(message["status"])
    return None


def _response_body(sent: list[dict]) -> dict:
    raw = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return json.loads(raw) if raw else {}


def test_chunked_streaming_cap_rejects_before_full_spool(env, offline_guard):
    """Oversized chunked uploads are rejected mid-stream, before full spool."""
    head = _multipart_head()
    chunks = [head + b"a" * (500 - len(head))] + [b"a" * 600] * 4
    total = sum(len(c) for c in chunks)
    sent, pulled = _stream_request(chunks, declare_length=None, max_body_bytes=1000)

    # Enforced mid-stream: only the chunks up to the cap were consumed.
    consumed = sum(pulled)
    assert consumed < total, "the full body must never be read/spooled"
    assert len(pulled) <= 2, "rejection happens at the overflowing chunk"
    # An error rejection, and no durable side effects.
    status = _response_status(sent)
    assert status is not None and status >= 400
    assert env.artifacts.stats().reservations == 0
    assert env.store.counts()["totals"]["jobs"] == 0
    env.artifacts.sweep((), grace_s=0, now=time.time() + 60)
    assert env.artifacts.stats().count == 0, "no orphan spool after oversize"


def test_chunked_multipart_oversize_returns_structured_413(env, offline_guard):
    """Post-overflow parse failures yield the documented 413 shape.

    FastAPI's form parser (fastapi/routing.py "There was an error parsing
    the body" catch-all) converts BodyLimitMiddleware's _BodyTooLarge into
    its own 400 below the middleware.  The middleware replaces any
    post-overflow response with the structured 413 exactly once.
    """
    head = _multipart_head()
    chunks = [head + b"a" * (500 - len(head))] + [b"a" * 600] * 4
    sent, _pulled = _stream_request(chunks, declare_length=None, max_body_bytes=1000)
    assert _response_status(sent) == 413
    body = _response_body(sent)
    assert set(body) == {"detail", "code", "retry_after_s"}
    assert body["code"] == "payload_too_large"


def test_declared_length_over_cap_rejected_without_reading_body(
    env, offline_guard
):
    """A declared Content-Length above the cap is rejected pre-stream."""
    head = _multipart_head()
    chunks = [head + b"a" * 100, b"a" * 100]
    sent, pulled = _stream_request(
        chunks, declare_length=99_999, max_body_bytes=1000
    )
    assert _response_status(sent) == 413
    body = _response_body(sent)
    assert set(body) == {"detail", "code", "retry_after_s"}
    assert body["code"] == "payload_too_large"
    assert sum(pulled) == 0, "not a single body byte is read"
    assert env.store.counts()["totals"]["jobs"] == 0


def test_declared_vs_actual_size_mismatch_handling(env, offline_guard):
    """Streaming caps govern the actual body; declared governs pre-checks.

    * declared under the cap but actual stream over it -> mid-stream
      rejection before the full body is consumed;
    * declared over the cap but actual body tiny -> rejected up front
      without reading (the declared size is what admission can budget).
    """
    head = _multipart_head()
    # Declared 500 (< 1000) but the stream carries 2500+ bytes.
    chunks = [head + b"a" * (500 - len(head))] + [b"a" * 600] * 4
    sent, pulled = _stream_request(
        chunks, declare_length=500, max_body_bytes=1000
    )
    status = _response_status(sent)
    assert status is not None and status >= 400
    assert sum(pulled) < sum(len(c) for c in chunks), "cap wins over declared size"

    # Declared over the cap but tiny actual body: rejected without reading.
    sent, pulled = _stream_request(
        [head + b"a" * 10], declare_length=99_999, max_body_bytes=1000
    )
    assert _response_status(sent) == 413
    assert sum(pulled) == 0
    assert env.artifacts.stats().reservations == 0
    assert env.store.counts()["totals"]["jobs"] == 0


def test_upload_route_declared_oversize_413_shape_no_side_effects(
    env, offline_guard
):
    """Declared oversize through /api/upload is a structured 413."""
    app = FastAPI()
    app.include_router(routes.router)
    app.add_middleware(BodyLimitMiddleware, max_body_bytes=1000)
    with TestClient(app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
            data={"lyrics": "big"},
            headers=_headers("alice"),
        )
        assert resp.status_code == 413
        body = resp.json()
        assert set(body) == {"detail", "code", "retry_after_s"}
        assert body["code"] == "payload_too_large"
        assert "Retry-After" not in resp.headers
    assert env.store.counts()["totals"]["jobs"] == 0
    assert env.artifacts.stats().reservations == 0
