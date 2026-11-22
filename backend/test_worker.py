"""R4 supervisor/child lifecycle tests using deterministic offline fakes."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import ttml_fixer.worker as worker_module
from ttml_fixer.services.artifact_store import ArtifactRef, ArtifactStore
from ttml_fixer.services.job_store import JobStore
from ttml_fixer.worker import WorkerSupervisor

pytestmark = pytest.mark.usefixtures("offline_guard")

FAKE_PROCESSOR = "worker_test_runtime:fake_processor"


def _settings(root: Path, *, processing_deadline_s: float = 10.0) -> SimpleNamespace:
    state_dir = root / "state"
    return SimpleNamespace(
        state_dir=str(state_dir),
        db_path=str(state_dir / "jobs.sqlite3"),
        spool_dir=str(state_dir / "spool"),
        spool_max_bytes=8 * 1024 * 1024,
        disk_reserve_bytes=0,
        max_upload_bytes=64 * 1024 * 1024,
        worker_memory_max_bytes=2 * 1024 * 1024 * 1024,
        processing_deadline_s=processing_deadline_s,
        queue_wait_deadline_s=300.0,
        lease_ttl_s=6.0,
        worker_lock_ttl_s=6.0,
        work_max_attempts=2,
        artifact_sweep_grace_s=60.0,
        inference_workers=1,
    )


def _stores(root: Path, *, processing_deadline_s: float = 10.0):
    settings = _settings(root, processing_deadline_s=processing_deadline_s)
    state_dir = Path(settings.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    store = JobStore(
        settings.db_path,
        lease_ttl_s=settings.lease_ttl_s,
        worker_lock_ttl_s=settings.worker_lock_ttl_s,
        processing_deadline_s=processing_deadline_s,
        queue_wait_deadline_s=settings.queue_wait_deadline_s,
        max_attempts=settings.work_max_attempts,
    )
    artifacts = ArtifactStore(
        settings.spool_dir,
        spool_max_bytes=settings.spool_max_bytes,
        disk_reserve_bytes=settings.disk_reserve_bytes,
        grace_s=settings.artifact_sweep_grace_s,
    )
    return settings, store, artifacts


def _admit_upload(
    store: JobStore,
    artifacts: ArtifactStore,
    *,
    owner: str = "alice",
    work_key: str = "worker-test",
    audio: bytes = b"generated deterministic test audio",
):
    ref = artifacts.put_stream(audio)
    registered = store.register_artifact(
        (ref.id, ref.path_token, ref.sha256, ref.size, ref.kind)
    )
    admission = store.admit_job(
        owner=owner,
        work_key=work_key,
        normalized_inputs={
            "mode": "upload",
            "content_sha256": ref.sha256,
            "lyrics": "test line",
            "sentences": [],
            "context": {},
        },
        input_ref=registered,
    )
    return admission


def _worker(
    settings: Any,
    store: JobStore,
    artifacts: ArtifactStore,
    *,
    mock_mode: bool = False,
    processor_spec: str | None = FAKE_PROCESSOR,
    shutdown_grace_s: float = 0.15,
    heartbeat_interval_s: float = 0.05,
) -> WorkerSupervisor:
    return WorkerSupervisor(
        settings,
        store=store,
        artifacts=artifacts,
        mock_mode=mock_mode,
        processor_spec=processor_spec,
        poll_interval_s=0.02,
        shutdown_grace_s=shutdown_grace_s,
        child_startup_timeout_s=10.0,
        heartbeat_interval_s=heartbeat_interval_s,
        rss_reader=lambda _pid: 1024,
    )


def _wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def _required_work_id(admission: Any) -> str:
    if admission.work_id is None:
        raise AssertionError("admission did not create work")
    return admission.work_id


def _read_result(store: JobStore, artifacts: ArtifactStore, job_id: str, owner: str = "alice"):
    job = store.get_job(job_id, owner)
    assert job is not None
    assert job.result_artifact_id
    ref = store.get_artifact(job.result_artifact_id)
    assert ref is not None
    fs_ref = ArtifactRef(ref.id, ref.path_token, ref.sha256, ref.size, ref.kind)
    with artifacts.open_read(fs_ref) as reader:
        return json.loads(reader.read().decode("utf-8")), ref


def test_worker_result_cache_metadata_requires_verified_output_and_actual_hash(monkeypatch):
    from ttml_fixer.services import cache_identity

    owner = "alice"
    scope = "owner:" + hashlib.sha256(owner.encode()).hexdigest()
    pipeline = {
        "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
        "configuration": {"device": "cpu", "dtype": "fp32"},
        "models": {"asr": {"revision": "a" * 40}},
        "models_resolved": True,
        "device_resolved": True,
        "cacheable": True,
    }
    monkeypatch.setattr(cache_identity, "pipeline_identity", lambda: pipeline)
    source_identity = {
        "provider": "upload",
        "content_sha256": "e" * 64,
    }
    cache_request = {
        "kind": "upload",
        "owner": owner,
        "scope": scope,
        "cacheable": True,
        "source_identity": source_identity,
        "recording_identity": {},
        "lyrics": "hello",
        "sentences": [],
        "source_lines": [],
        "shareable": False,
    }
    result = {
        "status": "completed",
        "ttml_content": "<ttml />",
        "words": [{
            "word": "hello", "start_ms": 0, "end_ms": 400,
            "verification_state": "verified_agreement",
        }],
        "degraded": [],
        "non_acoustic": False,
        "provenance": {
            "non_acoustic_output": False,
            "acoustic_timing_evidence": "acoustic",
            "source_identity": source_identity,
        },
        "verification": {"total": 1, "verified_agreement": 1},
    }

    entry = worker_module._build_cache_entry(cache_request, result, ttl_s=120)
    assert entry is not None
    assert entry["scope"] == scope
    assert entry["source_identity"]["content_sha256"] == "e" * 64
    assert "lookup_keys" not in entry  # pre-download search keys are not output identities

    result["provenance"]["synthetic"] = True
    assert worker_module._build_cache_entry(cache_request, result, ttl_s=120) is None
    result["provenance"].pop("synthetic")
    result["provenance"]["source_identity"] = {
        "provider": "upload", "content_sha256": "not-a-real-hash"
    }
    assert worker_module._build_cache_entry(cache_request, result, ttl_s=120) is None


def test_worker_runtime_source_identity_hashes_actual_upload_and_search_bytes():
    from ttml_fixer.worker_runtime import _source_identity_for_result

    payload = b"selected, verified, deterministic media bytes"
    expected_hash = hashlib.sha256(payload).hexdigest()
    upload = _source_identity_for_result("upload", {}, payload)
    assert upload == {"provider": "upload", "content_sha256": expected_hash}

    search = _source_identity_for_result(
        "search",
        {
            "provider_recording_id": "video-123",
            "spotify_uri": "spotify:track:abc",
            "isrc": "ISRC123",
            "version_tags": ["studio"],
        },
        payload,
    )
    assert search["content_sha256"] == expected_hash
    assert search["provider"] == "youtube_music"
    assert search["recording_id"] == "video-123"
    assert search["spotify_uri"] == "spotify:track:abc"


def test_worker_drops_malformed_optional_cache_hint(tmp_path: Path):
    settings, store, artifacts = _stores(tmp_path)
    try:
        input_ref = artifacts.put_stream(b"offline upload")
        registered = store.register_artifact(
            (input_ref.id, input_ref.path_token, input_ref.sha256, input_ref.size, "input")
        )
        admission = store.admit_job(
            owner="alice",
            work_key="invalid-cache-hint",
            normalized_inputs={
                "mode": "upload",
                "content_sha256": input_ref.sha256,
                "cache_request": {
                    "kind": "search",
                    "owner": "alice",
                    "scope": "owner:alice",
                    "recording_identity": {},
                },
            },
            input_ref=registered,
        )
        store.acquire_worker_lock("hint-worker")
        claim = store.claim_next(worker="hint-worker")
        assert claim is not None and claim.work_id == admission.work_id
        worker = _worker(settings, store, artifacts)
        command = worker._build_command(claim)
        assert command["cache_request"] is None
    finally:
        store.close()


def test_worker_claims_reads_reference_and_atomically_publishes(tmp_path: Path):
    settings, store, artifacts = _stores(tmp_path)
    try:
        admission = _admit_upload(store, artifacts)
        worker = _worker(settings, store, artifacts)
        assert worker.run(once=True) == 0

        job = store.get_job(admission.job_id, "alice")
        assert job is not None and job.status == "completed"
        work = store.get_work(_required_work_id(admission))
        assert work is not None and work.state == "done"
        result, ref = _read_result(store, artifacts, admission.job_id)
        provenance = result["provenance"]
        assert provenance["observed_input_bytes"] == len(b"generated deterministic test audio")
        assert provenance["child_pid"] != os.getpid()
        assert provenance["attempt"] == 1
        assert ref.kind == "result"
        assert work.result_ref == f"artifact:{ref.id}"

        state = json.loads((Path(settings.state_dir) / "worker-state.json").read_text())
        assert state["schema_version"] == 1
        assert state["state"] == "stopped"
        assert state["active_work_id"] is None
        assert state["memory_safe"] and state["disk_safe"]
        from ttml_fixer.config import read_worker_state

        api_state = read_worker_state(
            {"TTML_FIXER_STATE_DIR": settings.state_dir}, now=time.time()
        )
        assert api_state["state"] == "stopped"
        assert store.worker_lock_status() is None
    finally:
        store.close()


def test_worker_publication_atomically_caches_only_verified_result(tmp_path: Path, monkeypatch):
    from ttml_fixer.services import cache_identity

    settings, store, artifacts = _stores(tmp_path)
    try:
        audio = b"real bytes hash source"
        input_ref = artifacts.put_stream(audio)
        registered_input = store.register_artifact(
            (input_ref.id, input_ref.path_token, input_ref.sha256, input_ref.size, "input")
        )
        owner = "alice"
        scope = "owner:" + hashlib.sha256(owner.encode()).hexdigest()
        cache_request = {
            "kind": "upload",
            "owner": owner,
            "scope": scope,
            "cacheable": True,
            "source_identity": {
                "provider": "upload",
                "content_sha256": input_ref.sha256,
            },
            "recording_identity": {},
            "lyrics": "hello",
            "sentences": [],
            "source_lines": [],
            "shareable": False,
        }
        admission = store.admit_job(
            owner=owner,
            work_key="verified-worker-cache",
            normalized_inputs={
                "mode": "upload",
                "content_sha256": input_ref.sha256,
                "lyrics": "hello",
                "sentences": [],
                "context": {},
                "cache_request": cache_request,
            },
            input_ref=registered_input,
        )
        store.acquire_worker_lock("cache-worker")
        claim = store.claim_next(worker="cache-worker")
        assert claim is not None
        pipeline = {
            "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
            "configuration": {"device": "cpu", "dtype": "fp32"},
            "models": {"asr": {"revision": "a" * 40}},
            "models_resolved": True,
            "device_resolved": True,
            "cacheable": True,
        }
        monkeypatch.setattr(cache_identity, "pipeline_identity", lambda: pipeline)
        result_document = {
            "id": admission.work_id,
            "status": "completed",
            "ttml_content": "<ttml />",
            "words": [{
                "word": "hello", "start_ms": 0, "end_ms": 400,
                "verification_state": "verified_agreement",
            }],
            "degraded": [],
            "non_acoustic": False,
            "provenance": {
                "non_acoustic_output": False,
                "acoustic_timing_evidence": "acoustic",
                "source_identity": cache_request["source_identity"],
            },
            "verification": {"total": 1, "verified_agreement": 1},
        }
        expected = worker_module._build_cache_entry(
            cache_request, result_document, ttl_s=store.result_retention_s
        )
        assert expected is not None
        result_bytes = json.dumps(result_document).encode("utf-8")
        result_ref = artifacts.put_stream(result_bytes)
        worker = _worker(settings, store, artifacts)
        assert worker._publish(claim, {"artifact": {
            "id": result_ref.id,
            "path_token": result_ref.path_token,
            "sha256": result_ref.sha256,
            "size": result_ref.size,
            "kind": "result",
        }}) == "completed"
        entry = store.get_cache_entry(
            scope=scope, output_key=expected["output_key"]
        )
        assert entry is not None
        published_work = store.get_work(claim.work_id)
        assert published_work is not None
        assert entry.artifact_id == published_work.result_artifact_id
        assert entry.checksum == result_ref.sha256

        second = store.admit_job(
            owner=owner,
            work_key="same-content-after-download",
            normalized_inputs={
                "mode": "upload",
                "content_sha256": input_ref.sha256,
                "lyrics": "hello",
                "sentences": [],
                "context": {},
                "cache_request": cache_request,
            },
            input_ref=registered_input,
        )
        second_claim = store.claim_next(worker="cache-worker")
        assert second_claim is not None and second_claim.work_id == second.work_id
        probe = {
            "scope": expected["scope"],
            "output_key": expected["output_key"],
            "schema_fingerprint": expected["schema_fingerprint"],
            "config_fingerprint": expected["config_fingerprint"],
            "model_fingerprint": expected["model_fingerprint"],
            "source_identity": expected["source_identity"],
        }
        from dataclasses import replace

        false_cache_request = {
            **second_claim.work.normalized_inputs["cache_request"],
            "cacheable": False,
        }
        false_work = replace(
            second_claim.work,
            normalized_inputs={
                **second_claim.work.normalized_inputs,
                "cache_request": false_cache_request,
            },
        )
        assert worker._resolve_cache_probe(
            replace(second_claim, work=false_work), probe
        ) is None
        cached_ref = worker._resolve_cache_probe(second_claim, probe)
        assert cached_ref is not None
        assert cached_ref["id"] == result_ref.id
        assert worker._publish(second_claim, {"artifact": cached_ref}) == "completed"
        second_job = store.get_job(second.job_id, owner)
        assert second_job is not None and second_job.result_artifact_id == result_ref.id
    finally:
        store.close()


def test_worker_cache_probe_hits_after_child_hashes_actual_input(tmp_path: Path, monkeypatch):
    from ttml_fixer.services import cache_identity

    settings, store, artifacts = _stores(tmp_path)
    owner = "alice"
    scope = "owner:" + hashlib.sha256(owner.encode()).hexdigest()
    pipeline = {
        "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
        "configuration": {"device": "cpu", "dtype": "fp32"},
        "models": {"asr": {"revision": "a" * 40}},
        "models_resolved": True,
        "device_resolved": True,
        "cacheable": True,
    }
    monkeypatch.setattr(cache_identity, "pipeline_identity", lambda: pipeline)
    try:
        audio = b"verified uploaded audio bytes"
        input_ref = artifacts.put_stream(audio)
        registered_input = store.register_artifact(
            (input_ref.id, input_ref.path_token, input_ref.sha256, input_ref.size, "input")
        )
        cache_request = {
            "kind": "upload",
            "owner": owner,
            "scope": scope,
            "cacheable": True,
            "source_identity": {
                "provider": "upload",
                "content_sha256": input_ref.sha256,
            },
            "recording_identity": {},
            "lyrics": "hello",
            "sentences": [],
            "source_lines": [],
            "shareable": False,
        }
        normalized_inputs = {
            "mode": "upload",
            "content_sha256": input_ref.sha256,
            "lyrics": "hello",
            "sentences": [],
            "context": {},
            "cache_request": cache_request,
        }
        first = store.admit_job(
            owner=owner, work_key="cache-seed", normalized_inputs=normalized_inputs,
            input_ref=registered_input,
        )
        store.acquire_worker_lock("cache-seed")
        seed_claim = store.claim_next(worker="cache-seed")
        assert seed_claim is not None
        seed_result = {
            "status": "completed",
            "ttml_content": "<ttml />",
            "words": [{
                "word": "hello", "start_ms": 0, "end_ms": 400,
                "verification_state": "verified_agreement",
            }],
            "degraded": [],
            "non_acoustic": False,
            "provenance": {
                "non_acoustic_output": False,
                "acoustic_timing_evidence": "acoustic",
                "source_identity": cache_request["source_identity"],
            },
            "verification": {"total": 1, "verified_agreement": 1},
        }
        seed_ref = artifacts.put_stream(json.dumps(seed_result).encode("utf-8"))
        seed_worker = _worker(settings, store, artifacts)
        assert seed_worker._publish(seed_claim, {"artifact": {
            "id": seed_ref.id, "path_token": seed_ref.path_token,
            "sha256": seed_ref.sha256, "size": seed_ref.size, "kind": "result",
        }}) == "completed"
        store.release_worker_lock("cache-seed")

        second = store.admit_job(
            owner=owner, work_key="cache-probe-hit", normalized_inputs=normalized_inputs,
            input_ref=registered_input,
        )
        worker = _worker(
            settings,
            store,
            artifacts,
            processor_spec="worker_test_runtime:cache_probe_processor",
        )
        assert worker.run(once=True) == 0
        job = store.get_job(second.job_id, owner)
        assert job is not None and job.status == "completed"
        assert job.presentation["_cache_hit"] is True
        assert job.presentation["_cache_entry_id"] is not None
        assert job.result_artifact_id == seed_ref.id
        from ttml_fixer.services.submission import SubmissionService

        view_service = SubmissionService(store, artifacts, settings=settings)
        cached_result = view_service._load_result(job)
        assert cached_result is not None
        assert cached_result["id"] == second.job_id
        assert set(cached_result["timings_ms"]) == {"cache_lookup_ms"}
        second_work = store.get_work(_required_work_id(second))
        first_work = store.get_work(_required_work_id(first))
        assert second_work is not None and second_work.state == "done"
        assert first_work is not None and first_work.state == "done"
    finally:
        store.close()


def test_worker_child_is_reused_for_sequential_jobs(tmp_path: Path):
    settings, store, artifacts = _stores(tmp_path)
    stop = threading.Event()
    worker = _worker(settings, store, artifacts)
    worker.stop_event = stop
    try:
        first = _admit_upload(store, artifacts, work_key="reuse-a", audio=b"one")
        second = _admit_upload(store, artifacts, work_key="reuse-b", audio=b"two")
        errors: list[BaseException] = []

        def run():
            try:
                assert worker.run() == 0
            except BaseException as exc:  # surfaced in the test thread
                errors.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        assert _wait_for(
            lambda: all(
                (job := store.get_job(job_id, "alice")) is not None
                and job.status == "completed"
                for job_id in (first.job_id, second.job_id)
            )
        )
        worker.request_shutdown()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert not errors

        first_result, _ = _read_result(store, artifacts, first.job_id)
        second_result, _ = _read_result(store, artifacts, second.job_id)
        p1, p2 = first_result["provenance"], second_result["provenance"]
        assert p1["child_pid"] == p2["child_pid"]
        assert p1["model_load_count"] == p2["model_load_count"] == 1
        assert (p1["call_count"], p2["call_count"]) == (1, 2)
    finally:
        worker.request_shutdown()
        store.close()


def test_worker_restarts_crashed_child_with_bounded_attempts(tmp_path: Path, monkeypatch):
    settings, store, artifacts = _stores(tmp_path)
    monkeypatch.setenv("TTML_TEST_WORKER_BEHAVIOR", "crash-first")
    worker = _worker(settings, store, artifacts)
    worker.stop_event.clear()
    try:
        admission = _admit_upload(store, artifacts, work_key="crash-once")
        result_codes: list[int] = []

        def run():
            result_codes.append(worker.run())

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        assert _wait_for(
            lambda: (job := store.get_job(admission.job_id, "alice")) is not None
            and job.status == "completed"
        )
        worker.request_shutdown()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert result_codes == [0]
        work = store.get_work(_required_work_id(admission))
        assert work is not None and work.attempts == 2 and work.state == "done"
        result, _ = _read_result(store, artifacts, admission.job_id)
        assert result["provenance"]["attempt"] == 2
    finally:
        worker.request_shutdown()
        store.close()


def test_mock_mode_uses_same_store_flow_but_mock_result_namespace(tmp_path: Path):
    settings, store, artifacts = _stores(tmp_path)
    try:
        admission = _admit_upload(store, artifacts, work_key="mock-request")
        worker = _worker(settings, store, artifacts, mock_mode=True, processor_spec=None)
        assert worker.run(once=True) == 0
        result, ref = _read_result(store, artifacts, admission.job_id)
        work = store.get_work(_required_work_id(admission))
        assert work is not None and work.state == "done"
        assert ref.kind == "mock-result"
        assert work.result_ref == f"mock-artifact:{ref.id}"
        assert result["non_acoustic"] is True
        assert result["provenance"]["worker_mode"] == "mock"
        assert result["degraded"] == ["mock_inference"]
    finally:
        store.close()


@pytest.mark.parametrize("unsafe_signal", ["memory", "disk"])
def test_resource_guard_keeps_unsafe_state_and_does_not_claim(
    tmp_path: Path, monkeypatch, unsafe_signal: str
):
    settings, store, artifacts = _stores(tmp_path)
    try:
        admission = _admit_upload(store, artifacts, work_key=f"unsafe-{unsafe_signal}")
        if unsafe_signal == "memory":
            def rss_reader(_pid: int) -> int:
                return settings.worker_memory_max_bytes + 1
        else:
            settings.disk_reserve_bytes = 10
            def disk_usage(path: str | Path) -> SimpleNamespace:
                free = 1 if Path(path) == artifacts.root else 100
                return SimpleNamespace(free=free)

            monkeypatch.setattr(worker_module.shutil, "disk_usage", disk_usage)

            def rss_reader(_pid: int) -> int:
                return 1024
        worker = WorkerSupervisor(
            settings,
            store=store,
            artifacts=artifacts,
            rss_reader=rss_reader,
        )
        assert worker.run(once=True) == 3
        work = store.get_work(_required_work_id(admission))
        assert work is not None and work.state == "queued" and work.attempts == 0
        state = json.loads((Path(settings.state_dir) / "worker-state.json").read_text())
        assert state["state"] == "unsafe"
        assert state["memory_safe"] is (unsafe_signal != "memory")
        assert state["disk_safe"] is (unsafe_signal != "disk")
    finally:
        store.close()


def test_worker_refuses_to_run_in_legacy_in_process_mode(tmp_path: Path):
    settings, store, artifacts = _stores(tmp_path)
    try:
        settings.execution_mode = "in_process"
        admission = _admit_upload(store, artifacts, work_key="mode-mismatch")
        assert _worker(settings, store, artifacts).run(once=True) == 2
        work = store.get_work(_required_work_id(admission))
        assert work is not None and work.state == "queued" and work.attempts == 0
        assert store.worker_lock_status() is None
    finally:
        store.close()


def test_only_one_supervisor_can_own_the_host_lock(tmp_path: Path):
    settings, store, artifacts = _stores(tmp_path)
    first = _worker(settings, store, artifacts)
    try:
        thread = threading.Thread(
            target=lambda: first.run(), daemon=True
        )
        thread.start()
        assert _wait_for(
            lambda: (lock := store.worker_lock_status()) is not None
            and lock.owner == first.worker_id
        )
        state_path = Path(settings.state_dir) / "worker-state.json"
        state_before = json.loads(state_path.read_text())
        second = _worker(settings, store, artifacts)
        assert second.run(once=True) == 2
        assert json.loads(state_path.read_text())["worker_id"] == state_before["worker_id"]
        first.request_shutdown()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert store.worker_lock_status() is None
    finally:
        first.request_shutdown()
        store.close()


def test_deadline_terminates_isolated_child_and_fails_work(tmp_path: Path, monkeypatch):
    settings, store, artifacts = _stores(tmp_path, processing_deadline_s=0.4)
    monkeypatch.setenv("TTML_TEST_WORKER_BEHAVIOR", "block")
    monkeypatch.setenv("TTML_TEST_WORKER_READY_FILE", str(tmp_path / "child-ready"))
    monkeypatch.setenv("TTML_TEST_WORKER_RELEASE_FILE", str(tmp_path / "child-release"))
    try:
        admission = _admit_upload(store, artifacts, work_key="deadline")
        worker = _worker(settings, store, artifacts, shutdown_grace_s=0.1)
        assert worker.run(once=True) == 0
        job = store.get_job(admission.job_id, "alice")
        work = store.get_work(_required_work_id(admission))
        assert job is not None and job.status == "failed"
        assert work is not None and work.state == "failed"
        assert work.terminal_reason == "processing_deadline_exceeded"
        assert not worker.child_pid
    finally:
        store.close()


def test_shutdown_grace_requeues_work_after_killing_blocked_child(tmp_path: Path, monkeypatch):
    settings, store, artifacts = _stores(tmp_path, processing_deadline_s=30)
    ready_file = tmp_path / "child-ready"
    monkeypatch.setenv("TTML_TEST_WORKER_BEHAVIOR", "block")
    monkeypatch.setenv("TTML_TEST_WORKER_READY_FILE", str(ready_file))
    monkeypatch.setenv("TTML_TEST_WORKER_RELEASE_FILE", str(tmp_path / "child-release"))
    worker = _worker(settings, store, artifacts, shutdown_grace_s=0.08)
    try:
        admission = _admit_upload(store, artifacts, work_key="shutdown")
        results: list[int] = []
        thread = threading.Thread(target=lambda: results.append(worker.run()), daemon=True)
        thread.start()
        assert _wait_for(ready_file.exists)
        worker.request_shutdown()
        thread.join(timeout=10)
        assert not thread.is_alive()
        work = store.get_work(_required_work_id(admission))
        job = store.get_job(admission.job_id, "alice")
        assert work is not None and work.state == "queued" and work.attempts == 1
        assert job is not None and job.internal_state == "queued"
        assert results == [0]
    finally:
        worker.request_shutdown()
        store.close()


def test_lost_fencing_ownership_kills_child_without_publishing(tmp_path: Path, monkeypatch):
    settings, store, artifacts = _stores(tmp_path, processing_deadline_s=30)
    ready_file = tmp_path / "child-ready"
    monkeypatch.setenv("TTML_TEST_WORKER_BEHAVIOR", "block")
    monkeypatch.setenv("TTML_TEST_WORKER_READY_FILE", str(ready_file))
    monkeypatch.setenv("TTML_TEST_WORKER_RELEASE_FILE", str(tmp_path / "child-release"))
    worker = _worker(settings, store, artifacts, shutdown_grace_s=0.1)
    try:
        admission = _admit_upload(store, artifacts, work_key="fenced")
        results: list[int] = []
        thread = threading.Thread(target=lambda: results.append(worker.run()), daemon=True)
        thread.start()
        assert _wait_for(ready_file.exists)
        assert store.release_worker_lock(worker.worker_id)
        replacement = store.acquire_worker_lock("replacement-worker")
        assert replacement is not None
        report = store.reconcile(
            verify_artifact=lambda ref: artifacts.verify(
                ArtifactRef(ref.id, ref.path_token, ref.sha256, ref.size, ref.kind)
            )
        )
        assert admission.work_id in report.requeued
        thread.join(timeout=10)
        assert not thread.is_alive()
        work = store.get_work(_required_work_id(admission))
        job = store.get_job(admission.job_id, "alice")
        assert work is not None and work.state == "queued"
        assert job is not None and job.result_artifact_id is None
        assert results == [2]
        assert store.release_worker_lock("replacement-worker")
    finally:
        worker.request_shutdown()
        store.close()


def test_worker_import_smoke_does_not_import_model_stack():
    code = (
        "import sys; import ttml_fixer.worker; "
        "print(any(name == 'torch' or name.startswith('torch.') "
        "or name == 'numpy' or name.startswith('numpy.') "
        "for name in sys.modules))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert completed.stdout.strip() == "False"


def test_ipc_is_bounded_and_contains_json_not_media():
    from ttml_fixer.worker_runtime import ChildProtocolError, encode_message

    with pytest.raises(ChildProtocolError, match="exceeds"):
        encode_message({"metadata": {"lyrics": "x" * (512 * 1024)}})
    payload = encode_message(
        {
            "protocol": 1,
            "type": "run",
            "work_id": "work-ref",
            "fencing_generation": 1,
            "attempt": 1,
            "metadata": {"mode": "upload", "lyrics": "bounded"},
            "input_artifact": {
                "id": "opaque",
                "path_token": "objects/ab/cd",
                "sha256": "f" * 64,
                "size": 10,
                "kind": "input",
            },
        }
    )
    decoded = json.loads(payload)
    assert "audio_bytes" not in decoded
    assert decoded["input_artifact"]["path_token"].startswith("objects/")
