"""R3 automated acceptance battery at the HTTP layer (roadmap §5 R3).

Runs the durable submission path end-to-end through ``FastAPI.TestClient``
with ``test_support`` scripted fakes on the pipeline/download seams and the
**real** ``services.validation`` module on the submission path.  Covers the
roadmap's R3 acceptance list:

* (a) hold fake inference on an event — submission/status stay available;
* (b) concurrent admission cannot exceed configured bounds;
* (c) one public search ID per request (no second inner job);
* (d) disconnect/oversize cleanup (reservation released, no orphan spool);
* (e) durable post-restart polling (``test_support.process`` pattern);
* (f) fairness across three fake principals (round-robin, FIFO within each);

plus cross-owner status/download isolation, ETag/304 unchanged polls, and
the unchanged legacy response fields (``test_api_contract.py`` stays green).

Offline and deterministic: scripted fakes, an egress-blocking offline guard,
no weights, no network.  The route module imports the model stack at
collection time (same as ``test_routes_durable``), so the import blocker is
armed per test body through the locally shadowed ``offline_guard`` fixture
(``test_submission`` documents why the stock fixture cannot be used with
async Windows infrastructure).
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
from starlette.requests import ClientDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # noqa: E402

from test_submission import (  # noqa: E402  (shared fakes)
    DownloadFake,
    FakeSettings,
    PipelineFake,
    _build,
    _wav_bytes,
)
from test_support import clock as clock_mod  # noqa: E402
from test_support import (
    fakes,  # noqa: E402
    process,  # noqa: E402
)
from test_support.guard import (  # noqa: E402
    NetworkAccessViolation,
    guard_offline,
)
from ttml_fixer import routes  # noqa: E402
from ttml_fixer.main import BodyLimitMiddleware  # noqa: E402
from ttml_fixer.services import submission  # noqa: E402

LEGACY_BODY_KEYS = {
    "id",
    "status",
    "ttml_content",
    "words",
    "error",
    "degraded",
    "notes",
    "timings_ms",
    "provenance",
    "confidence",
    "recording_identity",
    "client_playback_offset_ms",
}
ADDITIVE_BODY_KEYS = {"terminal_reason", "queue"}
LEGACY_STATUSES = {
    "pending",
    "downloading",
    "transcribing",
    "aligning",
    "formatting",
    "completed",
    "failed",
}


def _network_violation(*_args: Any, **_kwargs: Any) -> None:
    raise NetworkAccessViolation(
        "network access attempted inside an offline-guarded test"
    )


#: Windows event-loop self-pipes are loopback ``socketpair`` connections;
#: allowing *only* these keeps external egress blocked while asyncio
#: infrastructure keeps working under the guard.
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
    """Offline guard adapted for Windows asyncio (see ``test_submission``).

    Import/weight blocking intact; network **egress** is blocked (connect /
    connect_ex / sendto / create_connection / DNS / urlopen) except for
    loopback self-pipe connections that the Windows proactor event loop
    creates via ``socket.socketpair()`` — external services can never be
    reached from a guarded test.
    """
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


# One pre-created event loop, reused by raw-ASGI tests via :func:`run` —
# plain process infrastructure shared across tests (they quiesce between
# runs), same as ``test_submission``.
_LOOP = asyncio.new_event_loop()


def run(coro: Any) -> Any:
    """Run ``coro`` to completion on the shared offline-guard-safe loop."""
    return _LOOP.run_until_complete(coro)


# ---------------------------------------------------------------------------
# Environment: durable service + scripted seams + real validation
# ---------------------------------------------------------------------------


@pytest.fixture()
def clock() -> Any:
    return clock_mod.FakeClock(start=1000.0)


@pytest.fixture()
def env(tmp_path: Path, clock: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Injected durable service, scripted pipeline/download, REAL validation.

    ``submission._validation`` is deliberately **not** stubbed: these tests
    exercise the real ``services.validation`` module on the upload path.
    """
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


def _upload(
    client: Any, label: str, principal: str | None = None, **kwargs: Any
) -> Any:
    return client.post(
        "/api/upload",
        files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
        data={"lyrics": label},
        headers=_headers(principal),
        **kwargs,
    )


def _wait_status(
    client: Any,
    job_id: str,
    principal: str | None,
    ready: Any,
    timeout: float = 15.0,
) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        resp = client.get(f"/api/status/{job_id}", headers=_headers(principal))
        assert resp.status_code == 200
        body = resp.json()
        if ready(body):
            return body
        if time.monotonic() > deadline:
            raise AssertionError(f"status never became ready: {body}")
        time.sleep(0.02)


_TERMINAL = lambda body: body["status"] in ("completed", "failed")  # noqa: E731


# ---------------------------------------------------------------------------
# (a) held inference: submission/status stay available
# ---------------------------------------------------------------------------


def test_blocked_inference_keeps_submission_and_status_available(
    env, offline_guard
):
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(
            gate,
            fakes.returns({"status": "completed", "ttml_content": "<ttml />"}),
        )
    )
    with TestClient(env.app) as client:
        resp = _upload(client, "blocking-a", "alice")
        assert resp.status_code == 200
        ack = resp.json()
        job_id = ack["id"]
        assert {"id", "message"} <= set(ack)

        # Status keeps answering while inference is held on the event.
        status = client.get(
            f"/api/status/{job_id}", headers=_headers("alice")
        )
        assert status.status_code == 200
        body = status.json()
        assert body["status"] in ("pending", "transcribing")
        assert body["status"] not in ("completed", "failed")

        # Another principal's submission is acknowledged while the first
        # job is stuck (the API is not serialized behind inference).
        resp_b = _upload(client, "blocking-b", "bob")
        assert resp_b.status_code == 200

        gate.set()
        final = _wait_status(client, job_id, "alice", _TERMINAL)
        assert final["status"] == "completed"
        assert final["ttml_content"] == "<ttml />"
        final_b = _wait_status(client, resp_b.json()["id"], "bob", _TERMINAL)
        assert final_b["status"] == "completed"


# ---------------------------------------------------------------------------
# (b) concurrent admission cannot exceed bounds
# ---------------------------------------------------------------------------


def test_concurrent_admission_cannot_exceed_bounds_http(env, offline_guard):
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(
            gate,
            fakes.returns({"status": "completed", "ttml_content": "<ttml />"}),
        )
    )
    with TestClient(env.app) as client:

        def submit(i: int) -> Any:
            return _upload(client, f"race-{i}", "alice")

        with ThreadPoolExecutor(max_workers=10) as pool:
            responses = list(pool.map(submit, range(10)))

        acked = [r for r in responses if r.status_code == 200]
        rejected = [r for r in responses if r.status_code == 429]
        assert len(acked) == 3, "atomic quota: never more than the bound"
        assert len(rejected) == 7
        for resp in rejected:
            body = resp.json()
            assert body["code"] == "principal_quota_exceeded"
            assert set(body) == {"detail", "code", "retry_after_s"}
            assert resp.headers.get("Retry-After")
        ids = {r.json()["id"] for r in acked}
        assert len(ids) == 3, "one public ID per accepted request"
        # The three admitted requests are the bound; nothing more is active.
        assert env.store.active_jobs("alice") == 3

        gate.set()
        for job_id in ids:
            _wait_status(client, job_id, "alice", _TERMINAL)


# ---------------------------------------------------------------------------
# (c) one public search ID per request (no second inner job)
# ---------------------------------------------------------------------------


def test_search_one_public_id_and_single_pipeline_call(env, offline_guard):
    with TestClient(env.app) as client:
        resp = client.post(
            "/api/sync-from-search",
            json={"title": "Track", "artist": "Artist", "lyrics": "x"},
            headers=_headers("alice"),
        )
        assert resp.status_code == 200
        ack = resp.json()
        assert {"id", "message"} <= set(ack)
        final = _wait_status(client, ack["id"], "alice", _TERMINAL)
        assert final["status"] == "completed"
        assert final["id"] == ack["id"]

    assert env.download.call_count == 1
    assert env.pipeline.call_count == 1, "exactly one pipeline invocation"
    counts = env.store.counts()["totals"]
    assert counts["jobs"] == 1, "no second authoritative inner job"


# ---------------------------------------------------------------------------
# (d) disconnect / oversize cleanup
# ---------------------------------------------------------------------------


def test_disconnect_mid_upload_leaves_no_orphan_state(env, offline_guard):
    """A client vanishing mid-body must not leave spool/jobs/reservations.

    Both disconnect surface forms are exercised: the ASGI ``http.disconnect``
    message and a transport exception raised from ``receive``.  Neither may
    acknowledge the upload or leave any durable/spool residue.  (FastAPI's
    form parser may draft a 400 body-parse error toward the vanished client
    — undeliverable in production — so the contract is "no 2xx/no
    acknowledgement", not "no response at all".)
    """
    boundary = "----TtmlAcceptance"
    partial = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="song.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + b"RIFF" + b"\x00" * 64  # truncated mid-part

    def run_disconnect(mode: str) -> list[dict]:
        app = FastAPI()
        app.include_router(routes.router)
        app.add_middleware(BodyLimitMiddleware, max_body_bytes=10 * 1024 * 1024)
        messages: list[dict] = [
            {"type": "http.request", "body": partial, "more_body": True}
        ]
        pulled: list[int] = []

        async def receive() -> dict:
            pulled.append(1)
            if messages:
                return messages.pop(0)
            if mode == "message":
                return {"type": "http.disconnect"}
            raise ClientDisconnect()

        sent: list[dict] = []

        async def send(message: dict) -> None:
            sent.append(message)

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
            "headers": [
                (
                    b"content-type",
                    f"multipart/form-data; boundary={boundary}".encode(),
                ),
                (b"content-length", str(len(partial)).encode()),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }
        asgi_app: Any = app
        run(asgi_app(scope, receive, send))
        assert pulled, "the body was streamed before the disconnect"
        return sent

    for mode in ("message", "raise"):
        sent = run_disconnect(mode)
        # No acknowledgement ever reached the vanished client.
        assert not any(
            m["type"] == "http.response.start" and m["status"] == 200
            for m in sent
        )
        # No durable state, no held reservation, no orphan spool.
        assert env.artifacts.stats().reservations == 0
        assert env.store.counts()["totals"]["jobs"] == 0
        env.artifacts.sweep((), grace_s=0, now=time.time() + 60)
        assert env.artifacts.stats().count == 0, (
            "no orphan spool after disconnect"
        )


def test_validation_rejection_releases_reservation_and_spool(
    env, offline_guard
):
    """Real validation rejects a garbage payload; cleanup is complete."""
    with TestClient(env.app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("song.wav", b"not-audio-bytes", "audio/wav")},
            headers=_headers("alice"),
        )
        assert resp.status_code == 415
        body = resp.json()
        assert set(body) == {"detail", "code", "retry_after_s"}
        assert body["code"] == "unsupported_media_type"
        assert body["retry_after_s"] is None
    assert env.artifacts.stats().reservations == 0
    assert env.store.counts()["totals"]["jobs"] == 0
    env.artifacts.sweep((), grace_s=0, now=time.time() + 60)
    assert env.artifacts.stats().count == 0, "failed spool is not orphaned"


def test_oversize_upload_is_413_and_releases_reservation(env, offline_guard):
    env.settings.max_upload_bytes = 64
    with TestClient(env.app) as client:
        resp = _upload(client, "huge", "alice")
        assert resp.status_code == 413
        body = resp.json()
        assert set(body) == {"detail", "code", "retry_after_s"}
        assert body["code"] == "payload_too_large"
        assert "Retry-After" not in resp.headers
    assert env.artifacts.stats().reservations == 0
    assert env.store.counts()["totals"]["jobs"] == 0


# ---------------------------------------------------------------------------
# (e) durable post-restart polling (real killed OS process)
# ---------------------------------------------------------------------------


class _StoreWorker(process.WorkerHandle):
    """``WorkerHandle`` aimed at the job-store worker script (see test_submission)."""

    def __init__(self, *command: str, timeout: float = 30.0) -> None:
        root = Path(__file__).resolve().parent
        super().__init__(
            *command, timeout=timeout, env={"PYTHONPATH": str(root / "src")}
        )

    @property
    def argv(self) -> tuple[str, ...]:
        root = Path(__file__).resolve().parent
        import sys as _sys

        return (
            _sys.executable,
            str(root / "test_job_store_worker.py"),
            *self.command,
        )


def test_status_polling_survives_api_restart(tmp_path: Path, offline_guard):
    db = tmp_path / "jobs.sqlite3"
    ack = tmp_path / "ack.json"
    handle = _StoreWorker(
        "admit",
        "--db", str(db),
        "--owner", "alice",
        "--work-key", "wk-1",
        "--out", str(ack),
        "--sleep", "60",
    ).spawn()
    assert process.wait_for_path(ack, timeout=20), "acknowledgement never arrived"
    handle.wait_killed()
    record = json.loads(ack.read_text(encoding="utf-8"))

    # "Restart": a fresh API stack over the same durable files.
    clock = clock_mod.FakeClock(start=1000.0)
    store, artifacts, controller, service = _build(
        tmp_path, clock, FakeSettings()
    )
    submission.set_service(service)
    app = FastAPI()
    app.include_router(routes.router)
    try:
        with TestClient(app) as client:
            resp = client.get(
                f"/api/status/{record['job_id']}", headers=_headers("alice")
            )
            assert resp.status_code == 200, "acknowledged job vanished after restart"
            body = resp.json()
            assert body["id"] == record["job_id"]
            assert body["status"] == "pending"
            assert body["queue"]["state"] == "admitted"
            # Ownership still enforced across the restart.
            denied = client.get(
                f"/api/status/{record['job_id']}", headers=_headers("mallory")
            )
            assert denied.status_code == 404
    finally:
        submission.reset_service()
        service.close()
        store.close()


# ---------------------------------------------------------------------------
# (f) fairness: round-robin across principals, FIFO within each
# ---------------------------------------------------------------------------


def test_fairness_round_robin_three_principals_fifo(env, offline_guard):
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(
            gate,
            fakes.returns({"status": "completed", "ttml_content": "<ttml />"}),
        )
    )
    # Worst case for a global FIFO: one principal's whole backlog first.
    plan = [
        ("alice", "A1"), ("alice", "A2"),
        ("bob", "B1"), ("bob", "B2"),
        ("carol", "C1"), ("carol", "C2"),
    ]
    ids: list[tuple[str, str]] = []
    with TestClient(env.app) as client:
        for principal, label in plan:
            resp = _upload(client, label, principal)
            assert resp.status_code == 200
            ids.append((principal, resp.json()["id"]))
            env.clock.advance(1.0)  # distinct created_at per request
        gate.set()
        for owner, job_id in ids:
            _wait_status(client, job_id, owner, _TERMINAL)

    recorded = [call.args[1] for call in env.pipeline.calls]
    assert recorded == ["A1", "B1", "C1", "A2", "B2", "C2"], (
        "round-robin across principals, FIFO within each principal"
    )


# ---------------------------------------------------------------------------
# Ownership isolation, ETag polling, legacy fields
# ---------------------------------------------------------------------------


def test_cross_owner_status_and_download_isolation(env, offline_guard):
    gate = threading.Event()
    gate.set()  # complete immediately
    env.pipeline.set_default(
        fakes.returns({"status": "completed", "ttml_content": "<ttml />"})
    )
    with TestClient(env.app) as client:
        resp = _upload(client, "private", "alice")
        job_id = resp.json()["id"]
        _wait_status(client, job_id, "alice", _TERMINAL)

        mine = client.get(f"/api/status/{job_id}", headers=_headers("alice"))
        assert mine.status_code == 200
        fetch = client.get(f"/api/download/{job_id}", headers=_headers("alice"))
        assert fetch.status_code == 200
        assert fetch.text == "<ttml />"

        for principal in ("bob", "mallory", None):
            other = client.get(
                f"/api/status/{job_id}", headers=_headers(principal)
            )
            assert other.status_code == 404
            assert other.json() == {"detail": f"Job {job_id} not found"}
            denied = client.get(
                f"/api/download/{job_id}", headers=_headers(principal)
            )
            assert denied.status_code == 404


def test_etag_304_on_unchanged_polls(env, offline_guard):
    env.pipeline.set_default(
        fakes.returns({"status": "completed", "ttml_content": "<ttml />"})
    )
    with TestClient(env.app) as client:
        resp = _upload(client, "etag", "alice")
        job_id = resp.json()["id"]
        _wait_status(client, job_id, "alice", _TERMINAL)

        first = client.get(f"/api/status/{job_id}", headers=_headers("alice"))
        etag = first.headers["ETag"]
        assert etag
        again = client.get(f"/api/status/{job_id}", headers=_headers("alice"))
        assert again.headers["ETag"] == etag, "ETag stable while state unchanged"
        cached = client.get(
            f"/api/status/{job_id}",
            headers={**_headers("alice"), "If-None-Match": etag},
        )
        assert cached.status_code == 304
        assert cached.headers["ETag"] == etag

        # Summary polls are additive and also 304-capable.
        summary = client.get(
            f"/api/status/{job_id}?summary=1",
            headers={**_headers("alice"), "If-None-Match": etag},
        )
        assert summary.status_code == 304


def test_legacy_response_fields_unchanged(env, offline_guard):
    env.pipeline.set_default(
        fakes.returns({"status": "completed", "ttml_content": "<ttml />"})
    )
    with TestClient(env.app) as client:
        resp = _upload(client, "legacy", "alice")
        ack = resp.json()
        assert set(ack) == {"id", "message", "queue"}
        assert ack["message"] == "Processing started"
        job_id = ack["id"]

        body = _wait_status(client, job_id, "alice", _TERMINAL)
        assert LEGACY_BODY_KEYS.issubset(body), "legacy fields preserved"
        assert set(body) <= LEGACY_BODY_KEYS | ADDITIVE_BODY_KEYS
        assert body["status"] == "completed"
        assert body["status"] in LEGACY_STATUSES
        assert body["words"] == []
        assert body["ttml_content"] == "<ttml />"
        assert isinstance(body["timings_ms"], dict)
        assert isinstance(body["confidence"], dict)
        assert body["terminal_reason"] == "completed"
        assert isinstance(body["queue"], dict)
        assert body["queue"]["eta_s"] is None

        summary = client.get(
            f"/api/status/{job_id}?summary=1", headers=_headers("alice")
        )
        assert summary.status_code == 200
        assert {"id", "status"} <= set(summary.json())

        fetch = client.get(f"/api/download/{job_id}", headers=_headers("alice"))
        assert fetch.status_code == 200
        assert fetch.headers["content-type"].startswith("application/ttml+xml")
