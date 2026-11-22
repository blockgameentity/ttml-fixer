"""Durable HTTP route tests for the R3 submission path — offline, no models.

Exercises ``routes/__init__.py`` and the ``main.py`` body-limit middleware
over real ASGI/TestClient requests against a temporary durable backend
(``services/submission.py`` with tmp SQLite + spool, scripted fakes on the
pipeline/download seams from ``test_submission``):

* upload acknowledges after spooling + durable admission and completes
  through the durable store (status/download keep every legacy field and add
  only ``terminal_reason``/``queue``);
* status/download ownership isolation (one request never exposes another
  user's request; legacy 404 wording preserved);
* optional summary polls and ETag/304 for unchanged polls;
* one public search ID per request — the submission path performs exactly one
  pipeline invocation and never the legacy double-inner-job entry;
* structured rejections: 429/503 with ``Retry-After``, 413 for oversized
  payloads (both handler-level and ASGI streaming level);
* legacy error ``detail`` strings unchanged.

The route module imports the model stack (unlike the service tests), so this
module mirrors ``test_recording_lookup`` and runs without the import blocker;
network/provider behaviour is fully faked and the environment is mock mode.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from test_submission import (  # noqa: E402  (shared fakes)
    DownloadFake,
    FakeSettings,
    PipelineFake,
    ValidationStub,
    _build,
    _wav_bytes,
)
from test_support import clock as clock_mod  # noqa: E402
from test_support import fakes  # noqa: E402
from ttml_fixer import routes  # noqa: E402
from ttml_fixer.models import ProcessingResult, ProcessingStatus  # noqa: E402
from ttml_fixer.services import admission as admission_mod  # noqa: E402
from ttml_fixer.services import pipeline, submission  # noqa: E402


@pytest.fixture()
def clock():
    return clock_mod.FakeClock(start=1000.0)


@pytest.fixture()
def service_env(tmp_path, clock, monkeypatch):
    """Injected durable service + scripted seams + a small router app."""
    settings = FakeSettings()
    store, artifacts, controller, service = _build(tmp_path, clock, settings)
    validation = ValidationStub()
    pipeline_fake = PipelineFake()
    download = DownloadFake(tmp_path / "dl" / "track.wav")

    async def _cleanup(workdir):
        return None

    monkeypatch.setattr(submission, "_validation", lambda: validation)
    monkeypatch.setattr(submission, "call_pipeline_process_audio", pipeline_fake)
    monkeypatch.setattr(submission, "call_download_and_verify", download)
    monkeypatch.setattr(submission, "call_download_cleanup", _cleanup)
    submission.set_service(service)

    app = FastAPI()
    app.include_router(routes.router)

    env = SimpleNamespace(
        settings=settings,
        store=store,
        artifacts=artifacts,
        controller=controller,
        service=service,
        validation=validation,
        pipeline=pipeline_fake,
        download=download,
        app=app,
    )
    yield env
    submission.reset_service()
    service.close()
    store.close()


def _wait_status(client, job_id, headers, ready, timeout=15.0):
    deadline = time.monotonic() + timeout
    while True:
        resp = client.get(f"/api/status/{job_id}", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        if ready(body):
            return body
        if time.monotonic() > deadline:
            raise AssertionError(f"status never became ready: {body}")
        time.sleep(0.02)


# ---------------------------------------------------------------------------
# Upload: ack, durable completion, legacy fields + additive metadata
# ---------------------------------------------------------------------------


def test_upload_ack_completes_and_download_serves_ttml(service_env):
    gate = threading.Event()
    service_env.pipeline.set_default(
        fakes.blocks_until(gate, fakes.returns({
            "status": "completed", "ttml_content": "<ttml>ok</ttml>",
            "words": [{"word": "hey", "start_ms": 0, "end_ms": 400}],
        }))
    )
    headers = {"x-ttml-fixer-principal": "alice"}

    with TestClient(service_env.app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
            data={"lyrics": "hey"},
            headers=headers,
        )
        assert resp.status_code == 200
        ack = resp.json()
        assert ack["id"]
        assert ack["message"] == "Processing started"  # legacy wording
        assert ack["queue"]["eta_s"] is None  # no fake countdown

        # Durable status is available while fake inference blocks.
        status = client.get(f"/api/status/{ack['id']}", headers=headers).json()
        assert status["status"] in ("pending", "downloading", "transcribing",
                                    "aligning", "formatting")
        assert status["ttml_content"] is None
        assert set(status) >= {
            "id", "status", "ttml_content", "words", "error", "degraded",
            "notes", "timings_ms", "provenance", "confidence",
            "recording_identity", "client_playback_offset_ms",
            "terminal_reason", "queue",
        }

        gate.set()
        body = _wait_status(
            client, ack["id"], headers, lambda b: b["status"] == "completed"
        )
        assert body["ttml_content"] == "<ttml>ok</ttml>"
        assert body["terminal_reason"] == "completed"
        assert body["words"] == [{"word": "hey", "start_ms": 0, "end_ms": 400}]

        dl = client.get(f"/api/download/{ack['id']}", headers=headers)
        assert dl.status_code == 200
        assert dl.text == "<ttml>ok</ttml>"
        assert dl.headers["content-type"].startswith("application/ttml+xml")
        assert "lyrics_" in dl.headers["content-disposition"]


def test_status_and_download_ownership_isolation(service_env):
    gate = threading.Event()
    service_env.pipeline.set_default(
        fakes.blocks_until(gate, fakes.returns({"status": "completed",
                                                "ttml_content": "<ttml />"}))
    )
    alice = {"x-ttml-fixer-principal": "alice"}
    mallory = {"x-ttml-fixer-principal": "mallory"}

    with TestClient(service_env.app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
            headers=alice,
        )
        job_id = resp.json()["id"]
        assert (
            client.get(f"/api/status/{job_id}", headers=mallory).status_code == 404
        )
        assert (
            client.get(f"/api/download/{job_id}", headers=mallory).status_code == 404
        )
        # Anonymous callers share one legacy principal and never see alice's.
        assert (
            client.get(f"/api/status/{job_id}").status_code == 404
        )
        # Legacy 404 wording preserved.
        body = client.get(f"/api/status/{job_id}", headers=mallory).json()
        assert body["detail"] == f"Job {job_id} not found"
        # The owner still sees it.
        assert client.get(f"/api/status/{job_id}", headers=alice).status_code == 200
        # Download before completion: legacy 400 wording.
        resp = client.get(f"/api/download/{job_id}", headers=alice)
        assert resp.status_code == 400
        assert resp.json()["detail"].startswith("Job not completed (status: ")
        gate.set()


def test_status_summary_and_etag_304(service_env):
    gate = threading.Event()
    service_env.pipeline.set_default(
        fakes.blocks_until(gate, fakes.returns({"status": "completed",
                                                "ttml_content": "<ttml>done</ttml>"}))
    )
    headers = {"x-ttml-fixer-principal": "alice"}

    with TestClient(service_env.app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
            headers=headers,
        )
        job_id = resp.json()["id"]

        # Wait until the fake inference is running: durable state is now
        # stable (blocked on the gate), so unchanged polls must 304.
        full = _wait_status(
            client, job_id, headers, lambda b: b["status"] == "transcribing"
        )
        etag = client.get(
            f"/api/status/{job_id}", headers=headers
        ).headers["etag"]
        assert "ttml_content" in full  # legacy full body is the default

        # Optional summary poll.
        summary = client.get(
            f"/api/status/{job_id}?summary=1", headers=headers
        ).json()
        assert set(summary) == {
            "id", "status", "terminal_reason", "queue", "has_result",
            "request_fingerprint", "updated_at",
        }
        assert summary["has_result"] is False

        # Unchanged polls answer 304 with the current ETag (full or summary).
        for path in (f"/api/status/{job_id}", f"/api/status/{job_id}?summary=1"):
            resp = client.get(
                path, headers={**headers, "If-None-Match": etag}
            )
            assert resp.status_code == 304
            assert resp.headers["etag"] == etag

        # Completion changes the ETag; stale If-None-Match gets fresh data.
        gate.set()
        body = _wait_status(
            client, job_id, headers, lambda b: b["status"] == "completed"
        )
        resp = client.get(
            f"/api/status/{job_id}", headers={**headers, "If-None-Match": etag}
        )
        assert resp.status_code == 200
        assert resp.headers["etag"] != etag
        assert resp.json()["ttml_content"] == body["ttml_content"]


# ---------------------------------------------------------------------------
# One public search ID; the legacy double-inner-job entry is not used
# ---------------------------------------------------------------------------


def test_search_route_one_public_id_and_single_pipeline_job(service_env, monkeypatch):
    created: list[str] = []

    async def fake_pipeline(file_bytes, lyrics=None, sentences=None, context=None):
        inner_id = pipeline.create_job()
        created.append(inner_id)
        return {
            "id": inner_id,
            "status": "completed",
            "ttml_content": "<ttml />",
        }

    async def boom(**kwargs):
        raise AssertionError("the double-inner-job entry must not be used")

    monkeypatch.setattr(submission, "call_pipeline_process_audio", fake_pipeline)
    monkeypatch.setattr(pipeline, "process_from_search", boom)

    with TestClient(service_env.app) as client:
        resp = client.post(
            "/api/sync-from-search",
            json={"title": "Song", "artist": "Artist", "durationMs": 1000},
            headers={"x-ttml-fixer-principal": "alice"},
        )
        assert resp.status_code == 200
        ack = resp.json()
        assert ack["message"] == "Downloading and processing"
        public_id = ack["id"]

        body = _wait_status(
            client,
            public_id,
            {"x-ttml-fixer-principal": "alice"},
            lambda b: b["status"] == "completed",
        )
        assert body["id"] == public_id

    # Exactly ONE pipeline job identity was created for the whole request
    # (the legacy ``process_from_search`` path creates two: outer + inner).
    assert len(created) == 1, f"expected one pipeline job, got {created}"
    counts = service_env.store.counts()["totals"]
    assert counts["jobs"] == 1, "one public request row"
    assert counts["work_items"] == 1, "no second authoritative inner job"
    assert public_id not in created, "the public id is the durable job id"


def test_legacy_process_from_search_still_creates_two_inner_jobs(
    tmp_path, monkeypatch
):
    """Documents the legacy defect the durable path avoids (contrast test)."""
    created: list[str] = []

    async def fake_pipeline(file_bytes, lyrics=None, sentences=None, context=None):
        inner_id = pipeline.create_job()
        created.append(inner_id)
        return ProcessingResult(
            id=inner_id,
            status=ProcessingStatus.COMPLETED,
            ttml_content="<ttml />",
        )

    async def fake_download(query, duration_ms, **kwargs):
        path = tmp_path / "contrast.wav"
        path.write_bytes(b"audio")
        return path, 0.01

    async def fake_cleanup(_workdir):
        return None

    monkeypatch.setattr(pipeline.result_cache, "get", lambda _key: None)
    monkeypatch.setattr(pipeline.result_cache, "put", lambda *_a: None)
    monkeypatch.setattr(pipeline, "process_audio", fake_pipeline)
    from ttml_fixer.services import downloader

    monkeypatch.setattr(downloader, "download_and_verify", fake_download)
    monkeypatch.setattr(downloader, "cleanup_dir", fake_cleanup)

    before = set(pipeline._jobs)

    async def run():
        result = await pipeline.process_from_search("track", lyrics="hello")
        for _ in range(200):
            if result.status.value in ("completed", "failed"):
                break
            await asyncio.sleep(0.01)
        return result

    result = asyncio.run(run())
    assert result.status.value == "completed"
    # The legacy entry creates the outer job plus one inner job per request.
    assert len(set(pipeline._jobs) - before) == 2


# ---------------------------------------------------------------------------
# Structured rejections: 429/503 with Retry-After, 413 for payloads
# ---------------------------------------------------------------------------


def test_principal_quota_rejection_shape_429(service_env):
    service_env.settings.max_active_per_principal = 1
    gate = threading.Event()
    service_env.pipeline.set_default(fakes.blocks_until(gate))
    headers = {"x-ttml-fixer-principal": "alice"}

    with TestClient(service_env.app) as client:
        first = client.post(
            "/api/upload",
            files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
            headers=headers,
        )
        assert first.status_code == 200
        second = client.post(
            "/api/upload",
            files={"file": ("b.wav", _wav_bytes(), "audio/wav")},
            headers=headers,
        )
        assert second.status_code == 429
        assert second.headers.get("retry-after")
        body = second.json()
        assert set(body) == {"detail", "code", "retry_after_s"}
        assert body["code"] == "principal_quota_exceeded"
        assert float(body["retry_after_s"]) > 0
        gate.set()


def test_upload_validation_rejection_shape_413(service_env):
    service_env.validation.reject_upload = admission_mod.PayloadTooLargeError()
    with TestClient(service_env.app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("big.wav", b"x" * 32, "audio/wav")},
            headers={"x-ttml-fixer-principal": "alice"},
        )
        assert resp.status_code == 413
        body = resp.json()
        assert body["code"] == "payload_too_large"
        assert "detail" in body
        # The reservation was released and nothing durable was created.
        assert service_env.artifacts.stats().reservations == 0
        assert service_env.store.counts()["totals"]["jobs"] == 0


def test_body_limit_middleware_rejects_declared_oversize(tmp_path, clock):
    from ttml_fixer.main import BodyLimitMiddleware

    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware, max_body_bytes=1000)

    @app.post("/echo")
    async def echo(request: Request):
        await request.body()
        return {"ok": True}

    with TestClient(app) as client:
        resp = client.post("/echo", content=b"x" * 2000)
        assert resp.status_code == 413
        body = resp.json()
        assert body["code"] == "payload_too_large"
        assert set(body) == {"detail", "code", "retry_after_s"}


def test_body_limit_middleware_caps_streamed_chunked_bodies():
    """Chunked uploads without Content-Length are capped while streaming."""
    from ttml_fixer.main import BodyLimitMiddleware

    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware, max_body_bytes=1000)

    @app.post("/echo")
    async def echo(request: Request):
        await request.body()
        return {"ok": True}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/echo",
        "raw_path": b"/echo",
        "root_path": "",
        "scheme": "http",
        "query_string": b"",
        "headers": [(b"content-type", b"application/octet-stream")],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    chunks = [b"x" * 600, b"y" * 600]  # 1200 bytes > 1000 cap, streamed
    sent: list[dict] = []

    async def receive():
        if chunks:
            return {"type": "http.request", "body": chunks.pop(0), "more_body": True}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 413
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    assert json.loads(body)["code"] == "payload_too_large"


# ---------------------------------------------------------------------------
# Legacy error wording at the HTTP boundary (unchanged contract)
# ---------------------------------------------------------------------------


def test_legacy_route_error_messages_are_unchanged(service_env):
    with TestClient(service_env.app) as client:
        # An empty filename reaches the handler as a falsy ``file.filename``
        # (sent as a raw multipart part; httpx's files= drops empty names).
        boundary = "----TtmlBoundary"
        raw = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename=""\r\n'
            "Content-Type: audio/wav\r\n\r\n"
            "data\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        resp = client.post(
            "/api/upload",
            content=raw,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}"
            },
        )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "No file provided"

        resp = client.post(
            "/api/upload",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Empty file"

        resp = client.post(
            "/api/upload",
            files={"file": ("bad.xyz", b"data", "video/mp4")},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Unsupported audio format: xyz"

        resp = client.post("/api/sync-from-search", json={"album": "X"})
        assert resp.status_code == 400
        assert resp.json()["detail"] == "title or query is required"

        resp = client.get("/api/status/nope")
        assert resp.status_code == 404
        assert resp.json()["detail"] == "Job nope not found"


def test_main_app_registers_body_limit_middleware():
    from ttml_fixer.main import BodyLimitMiddleware, app

    classes = [m.cls for m in app.user_middleware]
    assert BodyLimitMiddleware in classes
    names = {getattr(cls, "__name__", "") for cls in classes}
    assert "CORSMiddleware" in names
