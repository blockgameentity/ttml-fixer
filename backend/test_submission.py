"""Durable submission service tests (roadmap R3.1/R3.3–R3.5) — offline.

Covers the one durable submission path in ``services/submission.py`` plus the
admission policy in ``services/admission.py`` and the fair claim ordering /
atomic quota extensions in ``services/job_store.py``:

* acknowledgement after safe spooling + durable admission, never after model
  execution (submission/status stay available while fake inference blocks on
  an event);
* one public request identity: search download+processing share one durable
  job and one pipeline invocation (the legacy double-inner-job path is not
  used);
* live-work dedup with subscriber attach; deduplication is not a quota
  bypass (subscribers count too);
* concurrent admission cannot exceed configured bounds (atomic quotas);
* round-robin fairness across at least three principals (FIFO within one);
* disconnect/oversize cleanup: reservations released, partial spool cleaned,
  durable work still needed by subscribers keeps running;
* durable post-restart polling using a real killed OS process
  (``test_support.process`` harness conventions).

Everything is deterministic and offline: the pipeline entry is monkeypatched
with ``test_support.fakes`` (blocking outcomes via ``asyncio.to_thread`` so
the event loop stays responsive), audio bytes come from ``test_support.wav``,
and the fake clock drives all store timestamps.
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
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from test_support import clock as clock_mod  # noqa: E402
from test_support import fakes, process, wav  # noqa: E402
from test_support.guard import NetworkAccessViolation, guard_offline  # noqa: E402
from ttml_fixer.services import admission as admission_mod  # noqa: E402
from ttml_fixer.services import artifact_store, job_store, submission  # noqa: E402

# Every test in this module must run offline (see the local ``offline_guard``
# fixture below for the Windows-asyncio adaptation of the network guard).
pytestmark = pytest.mark.usefixtures("offline_guard")


def _network_violation(*_args, **_kwargs):
    raise NetworkAccessViolation(
        "network access attempted inside an offline-guarded test "
        "(tests must not contact external services)"
    )


@pytest.fixture()
def offline_guard() -> Iterator[None]:
    """Offline guard adapted for Windows asyncio infrastructure.

    ``test_support.guard.guard_offline(block_network=True)`` replaces the
    ``socket.socket`` *name* with a raiser, which crashes the ProactorEventLoop
    self-pipe reader (``isinstance(conn, socket.socket)`` in
    ``windows_events.recv``) and silently loses cross-thread wakeups — any
    ``asyncio.to_thread`` then deadlocks.  Because the submission service is
    async, this module arms the same guard with import/weight blocking intact
    and blocks network **egress** instead of the socket constructor (connect /
    connect_ex / sendto / create_connection / DNS / urlopen): tests can still
    never contact external services, while loop self-pipes (local socketpairs)
    keep working.  Shadows the conftest fixture for this module only.
    """
    patches = [
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket.socket, "sendto"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
        (urllib.request, "urlopen"),
    ]
    saved: list[tuple[object, str, object]] = []
    with guard_offline(block_network=False):
        for obj, name in patches:
            saved.append((obj, name, getattr(obj, name)))
            setattr(obj, name, _network_violation)
        try:
            yield
        finally:
            for obj, name, original in saved:
                setattr(obj, name, original)


# One pre-created event loop, reused by every test via :func:`run` — plain
# process infrastructure shared across tests (they quiesce between runs).
_LOOP = asyncio.new_event_loop()


def run(coro):
    """Run ``coro`` to completion on the shared offline-guard-safe loop."""
    return _LOOP.run_until_complete(coro)


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------


class FakeSettings:
    """Resolved-settings stand-in with only the fields the services read."""

    def __init__(self, **overrides: int) -> None:
        self.max_concurrent_jobs = overrides.get("max_concurrent_jobs", 1)
        self.max_active_per_principal = overrides.get("max_active_per_principal", 3)
        self.max_queued_work = overrides.get("max_queued_work", 100)
        self.max_subscribers = overrides.get("max_subscribers", 1000)
        self.max_upload_bytes = overrides.get("max_upload_bytes", 1024 * 1024)
        self.execution_mode = "in_process"


class Rejection(Exception):
    """Structured rejection stand-in matching the services.validation shape."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        retry_after_s: float | None = None,
    ) -> None:
        self.http_status = status
        self.code = code
        self.public_message = message
        self.retry_after_s = retry_after_s
        super().__init__(message)


class ValidationStub:
    """Deterministic stand-in for ``services.validation`` (sibling module).

    Implements exactly the agreed interface the submission service calls:
    ``default_limits()``, ``validate_upload``, ``validate_search_request``,
    ``validate_lyrics``, ``validate_sentence_windows``.  Optional blocking
    simulates slow validation during a client disconnect.
    """

    def __init__(
        self,
        *,
        reject_upload: BaseException | None = None,
        reject_search: BaseException | None = None,
        block_entered: threading.Event | None = None,
        block_release: threading.Event | None = None,
    ) -> None:
        self.reject_upload = reject_upload
        self.reject_search = reject_search
        self.block_entered = block_entered
        self.block_release = block_release
        self.calls: list[tuple] = []

    def default_limits(self) -> SimpleNamespace:
        return SimpleNamespace()

    def _maybe_block(self) -> None:
        if self.block_entered is None:
            return
        self.block_entered.set()
        if self.block_release is not None:
            self.block_release.wait(10.0)

    def validate_upload(self, filename, content_type, data, *, limits=None):
        self.calls.append(("upload", filename, content_type, len(data)))
        self._maybe_block()
        if self.reject_upload is not None:
            raise self.reject_upload
        return SimpleNamespace(container="wav")

    def validate_search_request(self, query, context=None, *, limits=None):
        self.calls.append(("search", query))
        if self.reject_search is not None:
            raise self.reject_search
        return SimpleNamespace(query=query)

    def validate_lyrics(self, text, *, limits=None):
        self.calls.append(("lyrics", len(text or "")))

    def validate_sentence_windows(self, windows, *, limits=None):
        self.calls.append(("sentences", len(windows)))


class PipelineFake(fakes.ScriptedFake):
    """Scriptable async pipeline entry built on ``test_support.fakes``.

    The dispatch runs in a worker thread (``asyncio.to_thread``) so blocking
    outcomes (``fakes.blocks_until``) never freeze the event loop — exactly
    the shape of a slow model call the API must stay responsive under.
    """

    fake_name = "pipeline"

    async def __call__(self, file_bytes, lyrics=None, sentences=None, context=None):
        return await asyncio.to_thread(
            self._dispatch,
            "process",
            file_bytes,
            lyrics,
            sentences,
            context=context,
            default=lambda *a, **k: {
                "id": "inner",
                "status": "completed",
                "ttml_content": "<ttml />",
                "words": [{"word": "hello", "start_ms": 0, "end_ms": 500}],
            },
        )


class DownloadFake(fakes.ScriptedFake):
    """Scriptable async search/download seam."""

    fake_name = "download"

    def __init__(self, audio_path: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        self._audio_path = audio_path

    async def __call__(self, query, duration_ms, **kwargs):
        def _default(*_a, **_k):
            self._audio_path.parent.mkdir(parents=True, exist_ok=True)
            self._audio_path.write_bytes(b"downloaded-audio")
            return (self._audio_path, 0.01)

        return await asyncio.to_thread(
            self._dispatch, "download", query, duration_ms, default=_default, **kwargs
        )


def _wav_bytes() -> bytes:
    fixture = wav.tone(wav.WavSpec(16000, 1), 0.05)
    return bytes(fixture.data)


def _build(tmp_path: Path, clock, settings: FakeSettings):
    store = job_store.JobStore(
        str(tmp_path / "jobs.sqlite3"),
        clock=clock.time,
        lease_ttl_s=60,
        max_attempts=2,
        worker_lock_ttl_s=120,
        queue_wait_deadline_s=300,
        processing_deadline_s=900,
        job_retention_s=3600,
        result_retention_s=7200,
        cache_count_cap=100,
        cache_byte_cap=10**9,
        sweep_grace_s=60,
    )
    artifacts = artifact_store.ArtifactStore(
        tmp_path / "spool",
        spool_max_bytes=10 * 1024 * 1024,
        disk_reserve_bytes=0,
        clock=clock.time,
    )
    controller = admission_mod.AdmissionController(
        store, artifacts, settings=settings, clock=clock.time
    )
    service = submission.SubmissionService(
        store,
        artifacts,
        controller,
        settings=settings,
        clock=clock.time,
    )
    return store, artifacts, controller, service


@pytest.fixture()
def clock():
    return clock_mod.FakeClock(start=1000.0)


@pytest.fixture()
def env(tmp_path, clock, monkeypatch):
    """Service stack with scripted fakes installed on the module seams."""
    settings = FakeSettings()
    store, artifacts, controller, service = _build(tmp_path, clock, settings)
    validation = ValidationStub()
    pipeline = PipelineFake()
    download = DownloadFake(tmp_path / "dl" / "track.wav")
    cleaned: list = []

    async def _cleanup(workdir):
        cleaned.append(workdir)

    monkeypatch.setattr(submission, "_validation", lambda: validation)
    monkeypatch.setattr(submission, "call_pipeline_process_audio", pipeline)
    monkeypatch.setattr(submission, "call_download_and_verify", download)
    monkeypatch.setattr(submission, "call_download_cleanup", _cleanup)

    async def _wait_called(fake, n=1, timeout=5.0):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while fake.call_count < n:
            if loop.time() > deadline:
                raise AssertionError(f"fake never reached {n} call(s)")
            await asyncio.sleep(0.005)

    ns = SimpleNamespace(
        clock=clock,
        settings=settings,
        store=store,
        artifacts=artifacts,
        controller=controller,
        service=service,
        validation=validation,
        pipeline=pipeline,
        download=download,
        cleaned=cleaned,
        wait_called=_wait_called,
    )
    yield ns
    service.close()
    store.close()


# ---------------------------------------------------------------------------
# R3 acceptance: ack before execution; status while inference blocks
# ---------------------------------------------------------------------------


def test_upload_ack_arrives_before_execution_while_inference_blocks(env):
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(gate, fakes.returns({
            "id": "inner", "status": "completed", "ttml_content": "<ttml />",
            "words": [{"word": "hello", "start_ms": 0, "end_ms": 500}],
        }))
    )

    async def main():
        ack = await env.service.submit_upload(
            _wav_bytes(), "hello lyrics", None, principal="alice"
        )
        # The ack is out while the (still unstarted or blocked) pipeline
        # has definitely not completed: no model execution was awaited.
        assert ack.id
        assert ack.message == "Processing started"
        assert ack.queue is not None
        assert ack.queue["eta_s"] is None  # never a fake countdown

        await env.wait_called(env.pipeline)
        # Status reads durable state while fake inference is blocked.
        view = await env.service.get_view(ack.id, "alice")
        assert view is not None
        assert view.job.status not in ("completed", "failed")
        assert view.body["ttml_content"] is None
        assert view.body["terminal_reason"] is None
        assert view.body["queue"]["state"] in ("admitted", "queued", "running")
        assert view.body["queue"]["worker_state"] in ("busy", "idle", "unknown")
        assert isinstance(view.body["queue"]["jobs_ahead"], int)

        gate.set()
        await env.service.quiesce()
        return ack

    ack = run(main())

    view = run(env.service.get_view(ack.id, "alice"))
    assert view.job.status == "completed"
    assert view.job.is_terminal
    assert view.result is not None
    assert view.body["ttml_content"] == "<ttml />"
    assert view.body["status"] == "completed"
    assert view.body["terminal_reason"] == "completed"
    assert view.body["words"] == [{"word": "hello", "start_ms": 0, "end_ms": 500}]


def test_worker_mode_enqueues_only_while_worker_is_offline(env, monkeypatch):
    from ttml_fixer import config

    env.settings.execution_mode = "worker"
    monkeypatch.setattr(
        config,
        "read_worker_state",
        lambda: {
            "schema_version": 1,
            "state": "offline",
            "heartbeat_at": None,
            "worker_id": None,
            "active_work_id": None,
            "memory_rss_bytes": None,
            "memory_safe": None,
            "disk_free_bytes": None,
            "disk_safe": None,
            "last_error_code": None,
        },
    )

    async def main():
        ack = await env.service.submit_upload(
            _wav_bytes(), "queued lyrics", None, principal="alice"
        )
        await env.service.quiesce()
        view = await env.service.get_view(ack.id, "alice")
        return ack, view

    ack, view = run(main())
    assert ack.id
    assert view is not None
    assert view.job.status == "pending"
    assert view.queue["worker_state"] == "unknown"
    work = env.store.get_work(view.job.work_id)
    assert work is not None and work.state == "queued"
    assert env.store.worker_lock_status() is None
    assert env.pipeline.call_count == 0, "worker-mode API must never execute inference"


def test_worker_unsafe_headroom_rejects_before_spooling(env, monkeypatch):
    from ttml_fixer import config

    env.settings.execution_mode = "worker"
    monkeypatch.setattr(
        config,
        "read_worker_state",
        lambda: {
            "schema_version": 1,
            "state": "unsafe",
            "heartbeat_at": 1000.0,
            "worker_id": "worker-a",
            "active_work_id": None,
            "memory_rss_bytes": 999,
            "memory_safe": False,
            "disk_free_bytes": 999,
            "disk_safe": True,
            "last_error_code": "memory_limit_exceeded",
        },
    )
    before = env.artifacts.stats()

    async def main():
        with pytest.raises(admission_mod.WorkerUnsafeError) as exc:
            await env.service.submit_upload(
                _wav_bytes(), "unsafe request", None, principal="alice"
            )
        assert exc.value.http_status == 503
        assert exc.value.code == "insufficient_capacity"
        assert exc.value.retry_after_s is not None

    run(main())
    assert env.artifacts.stats() == before
    assert env.store.counts()["totals"]["jobs"] == 0


def test_worker_headroom_is_rechecked_before_durable_admission(env, monkeypatch):
    from ttml_fixer import config

    env.settings.execution_mode = "worker"
    safe = {
        "state": "ready", "memory_safe": True, "disk_safe": True,
        "disk_free_bytes": 10**12,
    }
    unsafe = {
        "state": "unsafe", "memory_safe": False, "disk_safe": True,
        "disk_free_bytes": 10**12,
    }
    snapshots = iter((safe, unsafe))
    monkeypatch.setattr(config, "read_worker_state", lambda: next(snapshots))

    async def main():
        with pytest.raises(admission_mod.WorkerUnsafeError):
            await env.service.submit_upload(
                _wav_bytes(), "headroom changed", None, principal="alice"
            )

    run(main())
    assert env.store.counts()["totals"]["jobs"] == 0
    assert env.store.counts()["totals"]["work_items"] == 0
    assert env.artifacts.stats().reservations == 0


def test_full_status_body_is_legacy_fields_plus_additive_only(env):
    async def main():
        ack = await env.service.submit_upload(
            _wav_bytes(), None, None, principal="alice"
        )
        await env.service.quiesce()
        return await env.service.get_view(ack.id, "alice")

    view = run(main())
    legacy = {
        "id", "status", "ttml_content", "words", "error", "degraded", "notes",
        "timings_ms", "provenance", "confidence", "recording_identity",
        "client_playback_offset_ms",
    }
    assert legacy <= set(view.body)
    assert set(view.body) - legacy == {"terminal_reason", "queue"}


# ---------------------------------------------------------------------------
# R3 acceptance: one public search ID; no inner second job
# ---------------------------------------------------------------------------


def test_search_submission_has_one_public_id_and_one_pipeline_call(env):
    async def main():
        ack = await env.service.submit_search(
            title="Song",
            artist="Artist",
            artists=["Artist"],
            album="Album",
            duration_ms=1000,
            spotify_uri="spotify:track:x",
            lyrics="la la",
            principal="alice",
        )
        await env.service.quiesce()
        return ack

    ack = run(main())
    counts = env.store.counts()["totals"]
    assert counts["jobs"] == 1, "one public request job per submission"
    assert counts["work_items"] == 1, "no second (inner) authoritative job"
    # Exactly one pipeline invocation for download+processing combined.
    assert env.pipeline.call_count == 1
    assert env.download.call_count == 1
    # The public ID is the durable job ID, not any pipeline-internal id.
    job = env.store.get_job_any(ack.id)
    assert job is not None and job.owner == "alice"
    assert job.presentation["mode"] == "search"
    assert env.cleaned, "download workdir cleaned after processing"


def test_duplicate_submission_attaches_subscriber_and_runs_pipeline_once(env):
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(gate, fakes.returns({"status": "completed",
                                                "ttml_content": "<ttml />"}))
    )

    async def main():
        first = await env.service.submit_upload(
            _wav_bytes(), "same lyrics", None, principal="alice"
        )
        second = await env.service.submit_upload(
            _wav_bytes(), "same lyrics", None, principal="alice"
        )
        await env.wait_called(env.pipeline)
        gate.set()
        await env.service.quiesce()
        return first, second

    first, second = run(main())
    assert first.id != second.id, "each request keeps its own public job id"
    counts = env.store.counts()["totals"]
    assert counts["jobs"] == 2, "both subscribers have request rows"
    assert counts["work_items"] == 1, "duplicates join the live work item"
    assert env.pipeline.call_count == 1, "shared work executes exactly once"
    for job_id in (first.id, second.id):
        view = run(env.service.get_view(job_id, "alice"))
        assert view.job.status == "completed"
        assert view.result["ttml_content"] == "<ttml />"


# ---------------------------------------------------------------------------
# R3 acceptance: admission bounds and quota shapes
# ---------------------------------------------------------------------------


def test_per_principal_quota_rejects_with_429_and_retry_hint(env):
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(gate, fakes.returns({"status": "completed",
                                                "ttml_content": "<ttml />"}))
    )
    env.settings.max_active_per_principal = 2

    async def main():
        for _ in range(2):
            await env.service.submit_upload(
                _wav_bytes(), None, None, principal="alice"
            )
        await env.wait_called(env.pipeline, n=1)
        # A third new request is rejected while two are queued-or-running.
        with pytest.raises(admission_mod.PrincipalBusyError) as exc:
            await env.service.submit_upload(
                _wav_bytes(), "other lyrics", None, principal="alice"
            )
        err = exc.value
        assert err.http_status == 429
        assert err.code == "principal_quota_exceeded"
        assert err.retry_after_s is not None and err.retry_after_s > 0
        body = err.as_response()
        assert set(body) == {"detail", "code", "retry_after_s"}
        # Deduplication is not a quota bypass: a subscriber joining the
        # active work consumes per-principal capacity too.
        with pytest.raises(admission_mod.PrincipalBusyError):
            await env.service.submit_upload(
                _wav_bytes(), None, None, principal="alice"
            )
        # Another principal is unaffected by alice's quota.
        other = await env.service.submit_upload(
            _wav_bytes(), None, None, principal="bob"
        )
        gate.set()
        await env.service.quiesce()
        return other

    other = run(main())
    assert other.id


def test_global_queue_and_subscriber_limits_are_503(env):
    env.settings.max_queued_work = 2
    env.settings.max_subscribers = 3

    def admit(work_key: str, principal: str = "alice"):
        return env.controller.admit(principal=principal, work_key=work_key)

    first = admit("wk-1")
    second = admit("wk-2")
    assert first.work_created and second.work_created

    # Global unique queued-work bound: new work rejected (503).  Dedup is
    # owner-scoped, so a *different* principal with the same work key is new
    # work; a subscriber joining live work only happens inside one scope.
    with pytest.raises(admission_mod.QueueFullError) as exc:
        admit("wk-3")
    assert exc.value.http_status == 503
    assert exc.value.code == "queue_full"
    assert exc.value.retry_after_s is not None
    joiner = env.controller.admit(
        principal="alice", work_key="wk-1", kind="upload"
    )
    assert not joiner.work_created

    # Global active subscriber/request metadata bound counts every request
    # (a fresh principal passes its own per-principal check but the global
    # subscriber metadata bound still rejects it).
    with pytest.raises(admission_mod.SubscriberLimitError) as exc:
        env.controller.admit(principal="carol", work_key="wk-1", kind="upload")
    assert exc.value.http_status == 503
    assert exc.value.code == "subscriber_limit"


def test_concurrent_admission_cannot_exceed_configured_bounds(env):
    env.settings.max_active_per_principal = 3

    async def main():
        async def one(i: int):
            def _admit():
                return env.controller.admit(
                    principal="alice", work_key=f"wk-{i}", kind="search"
                )

            try:
                return await asyncio.to_thread(_admit)
            except admission_mod.AdmissionError as exc:
                return exc

        results = await asyncio.gather(*(one(i) for i in range(10)))
        return results

    results = run(main())
    admitted = [r for r in results if isinstance(r, job_store.Admission)]
    rejected = [r for r in results if isinstance(r, admission_mod.PrincipalBusyError)]
    assert len(admitted) == 3, "atomic quota: never more than the bound"
    assert len(rejected) == 7
    assert all(r.http_status == 429 for r in rejected)
    assert env.store.active_jobs("alice") == 3


def test_upload_oversize_is_413_and_releases_reservation(env):
    env.settings.max_upload_bytes = 64

    async def main():
        with pytest.raises(admission_mod.PayloadTooLargeError) as exc:
            await env.service.submit_upload(
                b"x" * 100, None, None, principal="alice"
            )
        assert exc.value.http_status == 413
        assert exc.value.code == "payload_too_large"
        # Reservation bookkeeping is clean and nothing durable was created.
        with pytest.raises(admission_mod.PayloadTooLargeError):
            env.controller.reserve_upload(100)
        assert env.artifacts.stats().reservations == 0
        assert env.store.counts()["totals"]["jobs"] == 0

    run(main())


def test_validation_failure_releases_reservation_and_spool(env):
    env.validation.reject_upload = Rejection(
        415, "unsupported_media_type", "The upload is not a supported audio container."
    )

    async def main():
        with pytest.raises(Rejection):
            await env.service.submit_upload(
                _wav_bytes(), None, None, principal="alice"
            )
        assert env.artifacts.stats().reservations == 0, "reservation released"
        assert env.store.counts()["totals"]["jobs"] == 0, "no durable commit"
        # The failed spool is unreferenced garbage: the sweeper reclaims it.
        report = env.artifacts.sweep((), grace_s=0, now=time.time() + 60)
        assert report.deleted, "invalid spooled upload is cleaned up"
        assert env.artifacts.stats().count == 0

    run(main())


def test_cancelled_request_releases_reservation_but_durable_work_survives(env):
    """A client disconnect must not cancel durable work (roadmap R8.7)."""
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(gate, fakes.returns({"status": "completed",
                                                "ttml_content": "<ttml />"}))
    )
    entered = threading.Event()
    release = threading.Event()

    async def main():
        # Simulate the disconnect racing the acknowledgement assembly: the
        # request task is cancelled while blocked just after admission.
        original = env.service._queue_meta

        def blocking_queue_meta(job_id):
            entered.set()
            release.wait(10.0)
            return original(job_id)

        env.service._queue_meta = blocking_queue_meta  # type: ignore[method-assign]
        task = asyncio.ensure_future(
            env.service.submit_upload(_wav_bytes(), None, None, principal="alice")
        )
        assert await asyncio.to_thread(entered.wait, 5.0), "admission never ran"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Reservation released even though the request died mid-ack.
        assert env.artifacts.stats().reservations == 0
        # Durable admission happened before the disconnect: the work is kept.
        assert env.store.active_jobs("alice") == 1
        release.set()
        gate.set()
        await env.service.quiesce()
        env.service._queue_meta = original  # type: ignore[method-assign]

    run(main())
    job = env.store.list_jobs("alice")[0]
    assert job.status == "completed", "durable work survived the disconnect"
    assert job.presentation["mode"] == "upload"


# ---------------------------------------------------------------------------
# R3 acceptance: fairness across three principals
# ---------------------------------------------------------------------------


def test_round_robin_across_three_principals_with_fifo_within_each(env):
    gate = threading.Event()
    env.pipeline.set_default(
        fakes.blocks_until(gate, fakes.returns({"status": "completed",
                                                "ttml_content": "<ttml />"}))
    )
    # Worst case for a global FIFO: one principal's whole backlog first.
    plan = [("alice", "A1"), ("alice", "A2"), ("bob", "B1"),
            ("bob", "B2"), ("carol", "C1"), ("carol", "C2")]

    async def main():
        for principal, label in plan:
            await env.service.submit_upload(
                _wav_bytes(), label, None, principal=principal
            )
            env.clock.advance(1.0)  # distinct created_at per request
        await env.wait_called(env.pipeline)
        gate.set()
        await env.service.quiesce()

    run(main())
    recorded = [call.args[1] for call in env.pipeline.calls]
    assert recorded == ["A1", "B1", "C1", "A2", "B2", "C2"], (
        "round-robin across principals, FIFO within each principal"
    )


def test_jobs_ahead_is_advisory_and_eta_unknown(env):
    async def main():
        a = await env.service.submit_upload(
            _wav_bytes(), "A", None, principal="alice"
        )
        b = await env.service.submit_upload(
            _wav_bytes(), "B", None, principal="alice"
        )
        await env.service.quiesce()
        return a, b

    a, b = run(main())
    view_a = run(env.service.get_view(a.id, "alice"))
    assert view_a.queue["eta_s"] is None
    assert view_a.queue["state"] == "completed"
    assert isinstance(view_a.queue["age_s"], float)
    view_b = run(env.service.get_view(b.id, "alice"))
    assert view_b.body["terminal_reason"] == "completed"


# ---------------------------------------------------------------------------
# Durable polling after restart (real killed OS process)
# ---------------------------------------------------------------------------


class _StoreWorker(process.WorkerHandle):
    """``WorkerHandle`` semantics, aimed at the job-store worker script."""

    def __init__(self, *command: str, timeout: float = 30.0) -> None:
        super().__init__(*command, timeout=timeout, env={"PYTHONPATH": str(ROOT / "src")})

    @property
    def argv(self) -> tuple[str, ...]:
        return (sys.executable, str(ROOT / "test_job_store_worker.py"), *self.command)


def test_polling_survives_process_kill_and_restart(tmp_path: Path):
    """Acknowledged jobs remain pollable after an API-process death."""
    db = tmp_path / "jobs.sqlite3"
    ack = tmp_path / "ack.json"
    handle = _StoreWorker(
        "admit", "--db", str(db), "--owner", "alice", "--work-key", "wk-1",
        "--out", str(ack), "--sleep", "60",
    ).spawn()
    assert process.wait_for_path(ack, timeout=20), "acknowledgement never arrived"
    handle.wait_killed()
    record = json.loads(ack.read_text(encoding="utf-8"))

    # "Restart": fresh stores over the same durable files, then poll.
    clock = clock_mod.FakeClock(start=1000.0)
    store, artifacts, controller, service = _build(
        tmp_path, clock, FakeSettings()
    )
    try:
        view = run(service.get_view(record["job_id"], "alice"))
        assert view is not None, "acknowledged job vanished after restart"
        assert view.job.status == "pending"
        assert not view.job.is_terminal
        assert view.body["queue"]["state"] == "admitted"
        assert view.summary["id"] == record["job_id"]
        # Ownership still enforced across the restart.
        assert run(service.get_view(record["job_id"], "mallory")) is None
    finally:
        service.close()
        store.close()


def test_result_artifact_round_trip_survives_reopen(tmp_path: Path, monkeypatch):
    """Completed results are served from durable artifacts after a reopen."""
    clock = clock_mod.FakeClock(start=1000.0)
    store, artifacts, controller, service = _build(tmp_path, clock, FakeSettings())
    pipeline = PipelineFake()
    monkeypatch.setattr(submission, "_validation", lambda: ValidationStub())
    monkeypatch.setattr(submission, "call_pipeline_process_audio", pipeline)

    async def run_first():
        ack = await service.submit_upload(
            _wav_bytes(), None, None, principal="alice"
        )
        await service.quiesce()
        return ack

    ack = run(run_first())
    service.close()
    store.close()

    # Reopen: a new service over the same files serves the stored result.
    store2, artifacts2, controller2, service2 = _build(tmp_path, clock, FakeSettings())
    try:
        view = run(service2.get_view(ack.id, "alice"))
        assert view is not None
        assert view.result is not None
        assert view.job.status == "completed"
        assert view.result["ttml_content"] == "<ttml />"
        etag_before = view.etag
        view_again = run(service2.get_view(ack.id, "alice"))
        assert view_again is not None
        assert view_again.etag == etag_before, "ETag stable for unchanged state"
    finally:
        service2.close()
        store2.close()
