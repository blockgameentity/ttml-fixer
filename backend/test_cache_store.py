"""R5 durable result-cache storage and failure-boundary tests (offline)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_support import clock as clock_mod
from ttml_fixer.services import artifact_store, cache_identity, job_store, submission

pytestmark = pytest.mark.usefixtures("offline_guard")


@pytest.fixture()
def clock():
    return clock_mod.FakeClock(start=1_000.0)


def _stack(tmp_path: Path, clock):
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
        tmp_path / "spool", spool_max_bytes=10**7, disk_reserve_bytes=0,
        clock=clock.time,
    )
    return store, artifacts


def _good_result() -> dict:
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


def _cache_metadata(scope: str, output_key: str = "a" * 64, **overrides) -> dict:
    metadata = {
        "scope": scope,
        "output_key": output_key,
        "schema_fingerprint": "b" * 64,
        "config_fingerprint": "c" * 64,
        "model_fingerprint": "d" * 64,
        "source_identity": {
            "provider": "upload",
            "content_sha256": "e" * 64,
        },
        "ttl_s": 120,
        "lookup_keys": ["search-request:" + "f" * 64],
    }
    metadata.update(overrides)
    return metadata


def _publish(store, artifacts, *, work_key="cache-work", cache_entry=None, now=None):
    admission = store.admit_job(owner="alice", work_key=work_key)
    store.acquire_worker_lock("worker-a")
    claim = store.claim_next(worker="worker-a")
    assert claim is not None
    result_bytes = json.dumps(_good_result(), sort_keys=True).encode()
    fs_ref = artifacts.put_stream(result_bytes)
    registered = store.register_artifact(
        job_store.ArtifactRef(
            fs_ref.id, fs_ref.path_token, fs_ref.sha256, fs_ref.size, "result"
        ),
        now=now,
    )
    store.begin_publish(claim.work_id, claim.fencing_generation, result_artifact=registered)
    store.complete_work(
        claim.work_id,
        claim.fencing_generation,
        result_artifact=registered,
        result_ref=f"artifact:{registered.id}",
        cache_entry=cache_entry,
        now=now,
    )
    return admission, claim, registered


def _cache_lookup(scope: str, output_key: str = "a" * 64, **overrides) -> dict:
    query = {
        "scope": scope,
        "output_key": output_key,
        "schema_fingerprint": "b" * 64,
        "config_fingerprint": "c" * 64,
        "model_fingerprint": "d" * 64,
    }
    query.update(overrides)
    return query


def test_completion_atomically_publishes_verified_cache_metadata(tmp_path, clock):
    store, artifacts = _stack(tmp_path, clock)
    try:
        scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        _admission, claim, ref = _publish(
            store,
            artifacts,
            cache_entry=_cache_metadata(scope),
            now=clock.time(),
        )
        work = store.get_work(claim.work_id)
        assert work is not None and work.state == "done"
        entry = store.get_cache_entry(scope=scope, output_key="a" * 64)
        assert entry is not None
        assert entry.artifact_id == ref.id
        assert entry.checksum == ref.sha256
        assert entry.size_bytes == ref.size
        assert entry.schema_fingerprint == "b" * 64
        assert entry.created_at == clock.time()
        assert entry.expires_at == clock.time() + 120
        assert json.loads(entry.source_identity)["content_sha256"] == "e" * 64
        alias = store.get_cache_entry(
            scope=scope, output_key="search-request:" + "f" * 64
        )
        assert alias is not None and alias.artifact_id == ref.id

        service = submission.SubmissionService(
            store, artifacts, settings=SimpleNamespace(execution_mode="in_process")
        )
        loaded = service._read_cache_candidate(entry)
        assert loaded is not None and loaded["status"] == "completed"
        assert artifacts.verify(artifact_store.ArtifactRef(
            ref.id, ref.path_token, ref.sha256, ref.size, "result"
        ))
    finally:
        store.close()


def test_cache_admission_is_owner_scoped_and_bypasses_queue_quotas(tmp_path, clock):
    store, artifacts = _stack(tmp_path, clock)
    try:
        scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        _publish(store, artifacts, cache_entry=_cache_metadata(scope), now=clock.time())
        hit = store.admit_job(
            owner="alice",
            work_key="new-live-key",
            scope="owner:alice",
            presentation={"client_playback_offset_ms": 777},
            cache_lookup=_cache_lookup(scope, source_sha256="e" * 64),
            max_active_per_principal=0,
            max_queued_work=0,
            max_subscribers=0,
        )
        assert hit.cache_hit is True
        assert hit.work_id is None
        assert hit.status == "completed"
        job = store.get_job(hit.job_id, "alice")
        assert job is not None and job.internal_state == "completed"
        assert hit.cache_entry is not None
        assert job.result_artifact_id == hit.cache_entry.artifact_id
        assert job.presentation["client_playback_offset_ms"] == 777
        assert store.get_job(hit.job_id, "bob") is None

        # Same key cannot disclose the cache row under another owner's scope.
        other_scope = "owner:" + hashlib.sha256(b"bob").hexdigest()
        miss = store.admit_job(
            owner="bob",
            work_key="new-live-key",
            scope="owner:bob",
            cache_lookup=_cache_lookup(other_scope, source_sha256="e" * 64),
        )
        assert miss.cache_hit is False and miss.work_created is True
    finally:
        store.close()


def test_cache_key_fingerprint_source_mismatch_is_a_miss(tmp_path, clock):
    store, artifacts = _stack(tmp_path, clock)
    try:
        scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        _publish(store, artifacts, cache_entry=_cache_metadata(scope), now=clock.time())
        for override in (
            {"schema_fingerprint": "0" * 64},
            {"config_fingerprint": "0" * 64},
            {"model_fingerprint": "0" * 64},
            {"source_sha256": "0" * 64},
        ):
            miss = store.admit_job(
                owner="alice",
                work_key="different-work",
                scope="owner:alice",
                cache_lookup=_cache_lookup(scope, **override),
            )
            assert miss.cache_hit is False
            store.cancel_job(miss.job_id, "alice")
    finally:
        store.close()


def test_corrupt_cache_artifact_is_verified_as_a_miss(tmp_path, clock):
    store, artifacts = _stack(tmp_path, clock)
    try:
        scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        _admission, _claim, ref = _publish(
            store, artifacts, cache_entry=_cache_metadata(scope), now=clock.time()
        )
        entry = store.get_cache_entry(scope=scope, output_key="a" * 64)
        assert entry is not None
        service = submission.SubmissionService(
            store, artifacts, settings=SimpleNamespace(execution_mode="in_process")
        )
        assert service._read_cache_candidate(entry) is not None
        (artifacts.root / ref.path_token).write_bytes(b"corrupt result")
        assert service._read_cache_candidate(entry) is None
        assert artifacts.verify(artifact_store.ArtifactRef(
            ref.id, ref.path_token, ref.sha256, ref.size, "result"
        )) is False
        assert store.invalidate_cache_entry(
            scope=scope, output_key="a" * 64, entry_id=entry.id
        ) is True
        assert store.get_cache_entry(scope=scope, output_key="a" * 64) is None
    finally:
        store.close()


def test_cache_expiry_and_pruning_are_fake_clock_deterministic(tmp_path, clock):
    store, artifacts = _stack(tmp_path, clock)
    try:
        scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        _publish(
            store,
            artifacts,
            cache_entry=_cache_metadata(scope, ttl_s=5),
            now=clock.time(),
        )
        assert store.get_cache_entry(scope=scope, output_key="a" * 64) is not None
        clock.advance(6)
        assert store.get_cache_entry(scope=scope, output_key="a" * 64) is None
        report = store.prune(now=clock.time())
        assert report.deleted_cache_entries
    finally:
        store.close()


def test_negative_download_backoff_is_bounded_metadata_and_expires(tmp_path, clock):
    store, _artifacts = _stack(tmp_path, clock)
    try:
        scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        store.record_download_failure(
            scope=scope, request_key="search-k", ttl_s=10_000, now=clock.time()
        )
        remaining = store.download_backoff_remaining(
            scope=scope, request_key="search-k", now=clock.time()
        )
        assert remaining == job_store.MAX_NEGATIVE_CACHE_TTL_S
        with pytest.raises(job_store.DownloadBackoffError):
            store.admit_job(
                owner="alice",
                work_key="search:search-k",
                scope="owner:alice",
                negative_cache_key="search-k",
                normalized_inputs={"cache_request": {"scope": scope}},
                now=clock.time(),
            )
        # Negative rows are never served as successful cache entries.
        assert store.get_cache_entry(
            scope=scope,
            output_key="__negative_download__:search-k",
            now=clock.time(),
        ) is None
        clock.advance(job_store.MAX_NEGATIVE_CACHE_TTL_S + 1)
        admission = store.admit_job(
            owner="alice",
            work_key="search:search-k",
            scope="owner:alice",
            negative_cache_key="search-k",
            normalized_inputs={"cache_request": {"scope": scope}},
            now=clock.time(),
        )
        assert admission.work_created is True
    finally:
        store.close()


def test_submission_cache_publication_respects_recorded_cacheability(tmp_path, clock, monkeypatch):
    store, artifacts = _stack(tmp_path, clock)
    try:
        pipeline = {
            "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
            "configuration": {"device": "cpu", "dtype": "fp32"},
            "models": {"asr": {"revision": "a" * 40}},
            "models_resolved": True,
            "device_resolved": True,
            "cacheable": True,
        }
        monkeypatch.setattr(cache_identity, "pipeline_identity", lambda: pipeline)
        owner = "alice"
        scope = "owner:" + hashlib.sha256(owner.encode()).hexdigest()
        source = {"provider": "youtube_music", "content_sha256": "e" * 64}
        request = {
            "kind": "search",
            "owner": owner,
            "scope": scope,
            "cacheable": False,
            "recording_identity": {},
            "lyrics": "hello",
            "sentences": [],
            "source_lines": [],
        }
        result = _good_result()
        result["provenance"]["source_identity"] = source
        service = submission.SubmissionService(
            store, artifacts, settings=SimpleNamespace(execution_mode="in_process")
        )
        assert service._build_cache_entry(
            {"cache_request": request, "lyrics": "hello"}, result, source
        ) is None
        request["cacheable"] = True
        assert service._build_cache_entry(
            {"cache_request": request, "lyrics": "hello"}, result, source
        ) is not None
    finally:
        store.close()


def test_pipeline_identity_is_stable_across_lazy_ranker_state(tmp_path, monkeypatch):
    from ttml_fixer.services import line_ranker

    monkeypatch.setattr(line_ranker, "_MODEL", None)
    api_identity = cache_identity.pipeline_identity()
    monkeypatch.setattr(
        line_ranker,
        "_MODEL",
        SimpleNamespace(_rows=[((0.1, 0.2), 1)], examples=481),
    )
    worker_identity = cache_identity.pipeline_identity()
    assert api_identity == worker_identity


def test_bounded_inputs_limits_nested_cache_metadata():
    oversized = {
        "lyrics": "a" * 200_000,
        "cache_request": {
            "lyrics": "b" * 200_000,
            "sentences": [{"text": "c" * 200_000}],
            "pipeline": {"nested": {"title": "d" * 200_000}},
        },
    }
    bounded = submission._bounded_inputs(oversized)
    assert len(json.dumps(bounded, ensure_ascii=False)) <= (
        submission.MAX_PERSISTED_INPUT_CHARS + 4096
    )
    assert len(bounded["cache_request"]["lyrics"]) < 200_000


def test_retryable_download_failure_does_not_create_negative_backoff(tmp_path, clock):
    store, _artifacts = _stack(tmp_path, clock)
    try:
        scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        admission = store.admit_job(
            owner="alice",
            work_key="retry-download",
            scope="owner:alice",
            negative_cache_key="search-retry",
            normalized_inputs={
                "mode": "search",
                "cache_request": {
                    "kind": "search",
                    "scope": scope,
                    "negative_cache_key": "search-retry",
                },
            },
        )
        store.acquire_worker_lock("retry-worker")
        first = store.claim_next(worker="retry-worker")
        assert first is not None
        assert store.fail_work(
            first.work_id,
            first.fencing_generation,
            error="temporary provider timeout",
            terminal_reason="download_failed",
            retryable=True,
        ) == "queued"
        assert store.download_backoff_remaining(
            scope=scope, request_key="search-retry"
        ) == 0
        second = store.claim_next(worker="retry-worker")
        assert second is not None and second.work_id == admission.work_id
        assert store.fail_work(
            second.work_id,
            second.fencing_generation,
            error="provider unavailable",
            terminal_reason="download_failed",
            retryable=False,
        ) == "failed"
        assert store.download_backoff_remaining(
            scope=scope, request_key="search-retry"
        ) > 0
    finally:
        store.close()


def test_interrupted_publication_never_leaves_a_partial_cache_entry(tmp_path, clock):
    store, artifacts = _stack(tmp_path, clock)
    scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
    try:
        admission = store.admit_job(owner="alice", work_key="crash-boundary")
        store.acquire_worker_lock("worker-a")
        claim = store.claim_next(worker="worker-a")
        assert claim is not None
        result_bytes = json.dumps(_good_result(), sort_keys=True).encode()
        fs_ref = artifacts.put_stream(result_bytes)
        registered = store.register_artifact(
            job_store.ArtifactRef(
                fs_ref.id, fs_ref.path_token, fs_ref.sha256, fs_ref.size, "result"
            )
        )
        store.begin_publish(claim.work_id, claim.fencing_generation, result_artifact=registered)
        assert store.get_cache_entry(scope=scope, output_key="a" * 64) is None
        store.close()

        # Simulate process loss after register/begin_publish but before the
        # completion transaction. Recovery finalizes the result, never a cache
        # row that was not committed atomically with completion.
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
        report = store.reconcile(verify_artifact=lambda _ref: True, now=clock.time())
        recovered_work = store.get_work(claim.work_id)
        recovered_job = store.get_job(admission.job_id, "alice")
        assert claim.work_id in report.finalized_publications
        assert recovered_work is not None and recovered_work.state == "done"
        assert recovered_job is not None and recovered_job.status == "completed"
        assert store.get_cache_entry(scope=scope, output_key="a" * 64) is None
    finally:
        store.close()


def test_identity_invalidation_covers_lyrics_config_models_and_version():
    pipeline = {
        "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
        "configuration": {"dtype": "fp32"},
        "models": {"asr": {"revision": "a" * 40}},
        "models_resolved": True,
        "device_resolved": True,
        "cacheable": True,
    }

    def key(*, lyrics="lyrics", version_tags=("studio",), pipe=None):
        return cache_identity.upload_work_identity(
            owner="alice",
            content_sha256="1" * 64,
            recording_identity={"spotify_uri": "spotify:track:abc", "version_tags": list(version_tags)},
            lyrics=lyrics,
            sentences=[{"start_ms": 0, "end_ms": 1000, "text": lyrics}],
            pipeline=pipe or pipeline,
        )

    base = key()
    assert base["cacheable"] is True
    assert key(lyrics="different lyrics")["key"] != base["key"]
    assert key(version_tags=("live",))["key"] != base["key"]
    assert key(pipe={**pipeline, "configuration": {"dtype": "fp16"}})["key"] != base["key"]
    assert key(pipe={**pipeline, "models": {"asr": {"revision": "b" * 40}}})["key"] != base["key"]
    assert cache_identity.upload_work_identity(
        owner="bob", content_sha256="1" * 64, recording_identity={"spotify_uri": "spotify:track:abc"},
        lyrics="lyrics", sentences=[{"start_ms": 0, "end_ms": 1000, "text": "lyrics"}],
        pipeline=pipeline,
    )["scope"] != base["scope"]
    unresolved = cache_identity.upload_work_identity(
        owner="alice", content_sha256="1" * 64, pipeline={**pipeline, "cacheable": False}
    )
    assert unresolved["cacheable"] is False


def test_pre_download_search_identity_never_becomes_a_completed_cache_lookup():
    request = {
        "cacheable": True,
        "kind": "search",
        "scope": "owner:" + hashlib.sha256(b"alice").hexdigest(),
        "lookup_key": "search-request:" + "f" * 64,
        "schema_fingerprint": "a" * 64,
        "config_fingerprint": "b" * 64,
        "model_fingerprint": "c" * 64,
        "pipeline": {"cacheable": True},
    }
    service = object.__new__(submission.SubmissionService)
    assert service._cache_lookup_spec(request) is None

    # Upload identities already contain the actual spooled-content SHA and
    # remain eligible for an admission-time cache lookup.
    request["kind"] = "upload"
    request["source_identity"] = {"content_sha256": "e" * 64}
    lookup = service._cache_lookup_spec(request)
    assert lookup is not None
    assert lookup["source_sha256"] == "e" * 64


def test_invalid_optional_cache_envelope_does_not_fail_result_completion(tmp_path, clock):
    store, artifacts = _stack(tmp_path, clock)
    try:
        scope = "owner:" + hashlib.sha256(b"alice").hexdigest()
        _admission, claim, _ref = _publish(
            store,
            artifacts,
            cache_entry=_cache_metadata(scope, ttl_s=float("nan")),
            now=clock.time(),
        )
        work = store.get_work(claim.work_id)
        assert work is not None and work.state == "done"
        assert store.get_cache_entry(scope=scope, output_key="a" * 64) is None
    finally:
        store.close()
