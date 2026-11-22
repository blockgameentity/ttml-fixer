"""Offline durable single-flight, subscriber, and cache-hit regressions.

Covers durable cache identity, subscriber bursts, and privacy under an offline
execution guard.
"""

import asyncio
import hashlib
import socket
import threading
import urllib.request
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from test_support import clock as clock_mod
from test_support import wav
from test_support.guard import NetworkAccessViolation, guard_offline
from ttml_fixer.services import admission as admission_mod
from ttml_fixer.services import artifact_store, cache_identity, job_store, submission

pytestmark = pytest.mark.usefixtures("offline_guard")

# Pre-create the Windows loop before the offline egress guard patches socket
# connect methods; Proactor self-pipes are local and must remain usable.
_LOOP = asyncio.new_event_loop()


def run(coro):
    return _LOOP.run_until_complete(coro)


def _network_violation(*_args, **_kwargs):
    raise NetworkAccessViolation("network access is forbidden in offline tests")


@pytest.fixture()
def offline_guard() -> Iterator[None]:
    # Keep Windows Proactor self-pipes working while preventing every network
    # egress path; model imports/weight loads remain blocked by guard_offline.
    patches = [
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket.socket, "sendto"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
        (urllib.request, "urlopen"),
    ]
    saved = []
    with guard_offline(block_network=False):
        for obj, name in patches:
            saved.append((obj, name, getattr(obj, name)))
            setattr(obj, name, _network_violation)
        try:
            yield
        finally:
            for obj, name, original in saved:
                setattr(obj, name, original)


@pytest.fixture()
def clock():
    return clock_mod.FakeClock(start=1_000.0)


class Settings:
    def __init__(self, *, parallel=1, active=200, queued=200, subscribers=1_000):
        self.max_concurrent_jobs = parallel
        self.max_active_per_principal = active
        self.max_queued_work = queued
        self.max_subscribers = subscribers
        self.max_upload_bytes = 1024 * 1024
        self.execution_mode = "in_process"
        self.submit_rate_limit_per_minute = 1_000


class Validation:
    def default_limits(self):
        return SimpleNamespace()

    def validate_upload(self, *_args, **_kwargs):
        return SimpleNamespace(container="wav")

    def validate_search_request(self, *_args, **_kwargs):
        return None

    def validate_lyrics(self, *_args, **_kwargs):
        return None

    def validate_sentence_windows(self, *_args, **_kwargs):
        return None


class Pipeline:
    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.gate = None
        self.lock = threading.Lock()

    async def __call__(self, file_bytes, lyrics=None, sentences=None, context=None):
        with self.lock:
            self.calls.append((bytes(file_bytes), lyrics, sentences, context))
        self.started.set()
        if self.gate is not None:
            await asyncio.to_thread(self.gate.wait, 10.0)
        return {
            "status": "completed",
            "ttml_content": "<ttml />",
            "words": [{
                "word": "hello", "start_ms": 0, "end_ms": 500,
                "verification_state": "verified_agreement",
            }],
            "degraded": [],
            "non_acoustic": False,
            "provenance": {
                "non_acoustic_output": False,
                "acoustic_timing_evidence": "acoustic",
            },
            "verification": {"total": 1, "verified_agreement": 1},
            "timings_ms": {"align": 420},
        }


def _audio() -> bytes:
    fixture = wav.tone(wav.WavSpec(16000, 1), 0.05)
    return bytes(fixture.data)


def _build(tmp_path, clock, monkeypatch, *, parallel=1):
    settings = Settings(parallel=parallel)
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
        cache_byte_cap=10**8,
        sweep_grace_s=60,
    )
    artifacts = artifact_store.ArtifactStore(
        tmp_path / "spool", spool_max_bytes=10 * 1024 * 1024,
        disk_reserve_bytes=0, clock=clock.time,
    )
    controller = admission_mod.AdmissionController(
        store, artifacts, settings=settings, clock=clock.time
    )
    service = submission.SubmissionService(
        store, artifacts, controller, settings=settings, clock=clock.time
    )
    validation = Validation()
    pipeline = Pipeline()
    pipeline_identity = {
        "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
        "configuration": {"dtype": "fp32", "device": "cpu"},
        "models": {"asr": {"revision": "a" * 40}},
        "models_resolved": True,
        "device_resolved": True,
        "cacheable": True,
    }
    monkeypatch.setattr(submission, "_validation", lambda: validation)
    monkeypatch.setattr(submission, "call_pipeline_process_audio", pipeline)
    monkeypatch.setattr(
        cache_identity,
        "pipeline_identity",
        lambda **_kwargs: pipeline_identity,
    )
    return SimpleNamespace(
        settings=settings,
        store=store,
        artifacts=artifacts,
        controller=controller,
        service=service,
        pipeline=pipeline,
        pipeline_identity=pipeline_identity,
    )


def _context(offset=0):
    return {
        "title": "Cache Test Song",
        "spotifyUri": "spotify:track:1234567890",
        "versionTags": ["studio"],
        "clientPlaybackOffsetMs": offset,
    }


def _key_for_first_job(env, job_id, owner="alice"):
    job = env.store.get_job(job_id, owner)
    assert job is not None
    return job.presentation["request_fingerprint"]


def test_hundred_concurrent_subscribers_share_one_run_then_hit_cache(tmp_path, clock, monkeypatch):
    env = _build(tmp_path, clock, monkeypatch)
    gate = threading.Event()
    env.pipeline.gate = gate
    audio = _audio()
    lyrics = "hello world"
    sentence = [{"start_ms": 0, "end_ms": 500, "text": "hello world"}]

    async def main():
        acknowledgements = await asyncio.gather(*(
            env.service.submit_upload(
                audio, lyrics, sentence, _context(offset), principal="alice"
            )
            for offset in range(100)
        ))
        await asyncio.to_thread(env.pipeline.started.wait, 5.0)
        assert env.pipeline.started.is_set()
        jobs = [env.store.get_job(ack.id, "alice") for ack in acknowledgements]
        assert all(job is not None for job in jobs)
        work_ids = {job.work_id for job in jobs if job is not None}
        assert len(work_ids) == 1
        assert len(env.pipeline.calls) == 1
        gate.set()
        await env.service.quiesce()

        work_id = next(iter(work_ids))
        assert env.store.get_work(work_id).state == "done"
        assert all(env.store.get_job(ack.id, "alice").status == "completed" for ack in acknowledgements)
        cache_scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        output_key = _key_for_first_job(env, acknowledgements[0].id)
        entry = env.store.get_cache_entry(scope=cache_scope, output_key=output_key)
        assert entry is not None
        assert entry.artifact_id == env.store.get_work(work_id).result_artifact_id

        # A verified cache hit is still a distinct authorized subscriber job,
        # preserves caller-specific playback state, and bypasses queue quotas.
        env.settings.max_active_per_principal = 0
        env.settings.max_queued_work = 0
        env.settings.max_subscribers = 0
        cached = await env.service.submit_upload(
            audio, lyrics, sentence, _context(987), principal="alice"
        )
        assert cached.status == "completed"
        cached_job = env.store.get_job(cached.id, "alice")
        assert cached_job is not None and cached_job.work_id is None
        assert cached_job.presentation["client_playback_offset_ms"] == 987
        view = await env.service.get_view(cached.id, "alice")
        assert view is not None
        assert view.body["client_playback_offset_ms"] == 987
        assert len(env.pipeline.calls) == 1

        # A tampered result is a miss: invalidate it and recompute rather than
        # trusting a DB row whose checksum no longer matches disk bytes.
        env.settings.max_active_per_principal = 200
        env.settings.max_queued_work = 200
        env.settings.max_subscribers = 1_000
        ref = env.store.get_artifact(entry.artifact_id)
        assert ref is not None
        (env.artifacts.root / ref.path_token).write_bytes(b"tampered")
        retry = await env.service.submit_upload(
            audio, lyrics, sentence, _context(1_234), principal="alice"
        )
        assert retry.status == "pending"
        await env.service.quiesce()
        assert len(env.pipeline.calls) == 2
        retried_job = env.store.get_job(retry.id, "alice")
        assert retried_job is not None and retried_job.status == "completed"

    try:
        run(main())
    finally:
        env.service.close()
        env.store.close()


def test_private_work_does_not_merge_across_owners(tmp_path, clock, monkeypatch):
    env = _build(tmp_path, clock, monkeypatch, parallel=2)
    gate = threading.Event()
    env.pipeline.gate = gate
    audio = _audio()

    async def main():
        alice, bob = await asyncio.gather(
            env.service.submit_upload(audio, "hello", None, _context(), principal="alice"),
            env.service.submit_upload(audio, "hello", None, _context(), principal="bob"),
        )
        await asyncio.to_thread(lambda: env.pipeline.started.wait(5.0))
        deadline = asyncio.get_running_loop().time() + 5.0
        while len(env.pipeline.calls) < 2 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.005)
        alice_job = env.store.get_job(alice.id, "alice")
        bob_job = env.store.get_job(bob.id, "bob")
        assert alice_job is not None and bob_job is not None
        assert alice_job.work_id != bob_job.work_id
        assert env.store.counts()["totals"]["work_items"] == 2
        assert len(env.pipeline.calls) == 2
        gate.set()
        await env.service.quiesce()
        assert env.store.get_job(alice.id, "alice").status == "completed"
        assert env.store.get_job(bob.id, "bob").status == "completed"

    try:
        run(main())
    finally:
        gate.set()
        env.service.close()
        env.store.close()


def test_cancelled_subscriber_does_not_cancel_other_subscribers(tmp_path, clock, monkeypatch):
    env = _build(tmp_path, clock, monkeypatch)
    gate = threading.Event()
    env.pipeline.gate = gate
    audio = _audio()

    async def main():
        first = await env.service.submit_upload(audio, "hello", None, _context(0), principal="alice")
        second = await env.service.submit_upload(audio, "hello", None, _context(900), principal="alice")
        await asyncio.to_thread(env.pipeline.started.wait, 5.0)
        first_job = env.store.get_job(first.id, "alice")
        second_job = env.store.get_job(second.id, "alice")
        assert first_job is not None and second_job is not None
        assert first_job.work_id == second_job.work_id
        result = env.store.cancel_job(first.id, "alice")
        assert result is True
        assert env.store.get_work(first_job.work_id).state == "running"
        gate.set()
        await env.service.quiesce()
        assert env.store.get_job(first.id, "alice").internal_state == "cancelled"
        assert env.store.get_job(second.id, "alice").internal_state == "completed"
        assert len(env.pipeline.calls) == 1

    try:
        run(main())
    finally:
        gate.set()
        env.service.close()
        env.store.close()


def test_search_cache_waits_for_verified_media_hash_then_skips_pipeline(tmp_path, clock, monkeypatch):
    env = _build(tmp_path, clock, monkeypatch)
    audio = _audio()
    path = tmp_path / "verified-search.wav"
    path.write_bytes(audio)
    downloads = 0

    async def fake_download(*_args, **_kwargs):
        nonlocal downloads
        downloads += 1
        return path, 0.05

    async def fake_cleanup(_workdir):
        return None

    monkeypatch.setattr(submission, "call_download_and_verify", fake_download)
    monkeypatch.setattr(submission, "call_download_cleanup", fake_cleanup)
    context = {
        **_context(),
        "providerRecordingId": "provider-video-7",
        "artists": ["Test Artist"],
        "clientPlaybackOffsetMs": 0,
    }

    async def main():
        first = await env.service.submit_search(
            principal="alice",
            query="Cache Test Song Test Artist",
            context=context,
            lyrics="hello",
        )
        assert first.status == "pending"
        await env.service.quiesce()
        first_job = env.store.get_job(first.id, "alice")
        assert first_job is not None and first_job.status == "completed"
        assert downloads == 1 and len(env.pipeline.calls) == 1

        second_context = {**context, "clientPlaybackOffsetMs": 888}
        second = await env.service.submit_search(
            principal="alice",
            query="Cache Test Song Test Artist",
            context=second_context,
            lyrics="hello",
        )
        assert second.status == "pending"  # provider bytes must be checked first
        await env.service.quiesce()
        second_job = env.store.get_job(second.id, "alice")
        assert second_job is not None and second_job.status == "completed"
        assert second_job.presentation["_cache_hit"] is True
        assert downloads == 2
        assert len(env.pipeline.calls) == 1
        view = await env.service.get_view(second.id, "alice")
        assert view is not None
        assert view.body["client_playback_offset_ms"] == 888
        assert set(view.body["timings_ms"]) == {"cache_lookup_ms"}

    try:
        run(main())
    finally:
        env.service.close()
        env.store.close()


def test_cache_hit_still_obeys_per_principal_request_rate_limit(tmp_path, clock, monkeypatch):
    env = _build(tmp_path, clock, monkeypatch)
    env.settings.submit_rate_limit_per_minute = 1
    audio = _audio()

    async def main():
        first = await env.service.submit_upload(
            audio, "hello", None, _context(), principal="alice"
        )
        await env.service.quiesce()
        with pytest.raises(admission_mod.RequestRateLimitError):
            await env.service.submit_upload(
                audio, "hello", None, _context(700), principal="alice"
            )
        job = env.store.get_job(first.id, "alice")
        assert job is not None and job.status == "completed"
        assert len(env.pipeline.calls) == 1

    try:
        run(main())
    finally:
        env.service.close()
        env.store.close()
