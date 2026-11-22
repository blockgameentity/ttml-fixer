"""Regression tests for recording-id result lookup and in-flight job reuse.

The limusic integration keys pipeline work by YouTube video id (passed as
``track_context.providerRecordingId``): the lyrics provider needs a fast lookup
of the latest completed result for a recording, and re-asking for the same song
must reuse the in-flight job instead of downloading the audio twice.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


def _fresh_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TTML_FIXER_MOCK_MODELS", "true")
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE", "true")
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE_DIR", str(tmp_path))


def _cache_identity(recording_id: str):
    from ttml_fixer.services.cache_identity import verified_output_identity

    return verified_output_identity(
        kind="search",
        owner="recording-lookup-fixture",
        source_identity={
            "provider": "fixture",
            "recording_id": recording_id,
            "content_sha256": hashlib.sha256(recording_id.encode()).hexdigest(),
        },
        recording_identity={"provider_recording_id": recording_id, "version_tags": []},
        pipeline={
            "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
            "configuration": {},
            "models": {},
            "models_resolved": True,
            "device_resolved": True,
            "cacheable": True,
        },
        shareable=False,
    )


def _trusted_result():
    return {
        "status": "completed",
        "ttml_content": "<tt />",
        "words": [{"word": "fixture", "verification_state": "verified_agreement"}],
        "degraded": [],
        "non_acoustic": False,
        "provenance": {
            "non_acoustic_output": False,
            "acoustic_timing_evidence": "acoustic",
        },
        "verification": {"verified_agreement": 1, "total": 1},
    }


def test_recording_index_round_trip(tmp_path, monkeypatch):
    from ttml_fixer.services import result_cache

    _fresh_cache(tmp_path, monkeypatch)
    identity = _cache_identity("vid123")
    key = identity["key"]
    result = _trusted_result()
    result_cache.put(key, result, scope=identity["scope"], identity=identity)
    result_cache.index_recording("vid123", key, scope=identity["scope"])

    assert result_cache.lookup_recording("vid123", scope=identity["scope"]) == result
    assert result_cache.lookup_recording("unknown") is None


def test_recording_index_overwrites_and_bounds(tmp_path, monkeypatch):
    from ttml_fixer.services import result_cache

    _fresh_cache(tmp_path, monkeypatch)
    identity = _cache_identity("index-bounds")
    result_cache.put(identity["key"], _trusted_result(), scope=identity["scope"], identity=identity)
    total = result_cache._RECORDING_INDEX_MAX + 10
    for i in range(total):
        result_cache.index_recording(f"vid{i}", identity["key"], scope=identity["scope"])

    index = result_cache._load_recording_index()
    assert len(index) == result_cache._RECORDING_INDEX_MAX
    # Oldest associations are dropped first; the newest one survives.
    assert "vid0" not in index
    assert index[f"vid{total - 1}"][identity["scope"]]["key"] == identity["key"]


def test_recording_index_is_inert_when_cache_disabled(tmp_path, monkeypatch):
    from ttml_fixer.services import result_cache

    monkeypatch.setenv("TTML_FIXER_MOCK_MODELS", "true")
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE", "false")
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE_DIR", str(tmp_path))
    result_cache.index_recording("vid", "key")

    assert result_cache.lookup_recording("vid") is None


def test_reuse_running_recording_job_matches_same_input_only():
    from ttml_fixer.models import ProcessingResult, ProcessingStatus
    from ttml_fixer.services import pipeline

    job_id = "jobreuse0"
    pipeline._jobs[job_id] = ProcessingResult(
        id=job_id, status=ProcessingStatus.DOWNLOADING
    )
    scope = "owner:recording-lookup-fixture"
    with pipeline._recording_jobs_lock:
        pipeline._recording_jobs[(scope, "vidreuse")] = (job_id, "key-a")
    try:
        assert pipeline._reuse_running_recording_job("vidreuse", "key-a", scope=scope) is not None
        # A different pipeline input (other lyrics/settings) is a different key.
        assert pipeline._reuse_running_recording_job("vidreuse", "key-b", scope=scope) is None
        assert pipeline._reuse_running_recording_job("vidother", "key-a", scope=scope) is None
        assert pipeline._reuse_running_recording_job("", "key-a", scope=scope) is None
        # A failed job is never reused; the retry may start a fresh one.
        pipeline._jobs[job_id].status = ProcessingStatus.FAILED
        assert pipeline._reuse_running_recording_job("vidreuse", "key-a") is None
    finally:
        with pipeline._recording_jobs_lock:
            pipeline._recording_jobs.pop((scope, "vidreuse"), None)
        pipeline._jobs.pop(job_id, None)


def test_result_by_recording_endpoint_reports_running_job(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    from fastapi.testclient import TestClient

    from ttml_fixer.main import app
    from ttml_fixer.models import ProcessingResult, ProcessingStatus
    from ttml_fixer.services import pipeline

    job_id = "jobrun0000"
    pipeline._jobs[job_id] = ProcessingResult(
        id=job_id, status=ProcessingStatus.DOWNLOADING
    )
    scope = _cache_identity("vidrunning")["scope"]
    with pipeline._recording_jobs_lock:
        pipeline._recording_jobs[(scope, "vidrunning")] = (job_id, "somekey")
    try:
        client = TestClient(app)
        foreign = client.get(
            "/api/result-by-recording/vidrunning",
            headers={"x-ttml-fixer-principal": "other-owner"},
        )
        assert foreign.status_code == 404
        resp = client.get(
            "/api/result-by-recording/vidrunning",
            headers={"x-ttml-fixer-principal": "recording-lookup-fixture"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["state"] == "running"
        assert body["job_id"] == job_id
    finally:
        with pipeline._recording_jobs_lock:
            pipeline._recording_jobs.pop((scope, "vidrunning"), None)
        pipeline._jobs.pop(job_id, None)


def test_result_by_recording_endpoint_serves_cached_result(tmp_path, monkeypatch):
    _fresh_cache(tmp_path, monkeypatch)
    from fastapi.testclient import TestClient

    from ttml_fixer.main import app
    from ttml_fixer.services import result_cache

    identity = _cache_identity("vidcached")
    key = identity["key"]
    result = _trusted_result()
    result_cache.put(key, result, scope=identity["scope"], identity=identity)
    result_cache.index_recording("vidcached", key, scope=identity["scope"])

    client = TestClient(app)
    foreign = client.get(
        "/api/result-by-recording/vidcached",
        headers={"x-ttml-fixer-principal": "other-owner"},
    )
    assert foreign.status_code == 404
    resp = client.get(
        "/api/result-by-recording/vidcached",
        headers={"x-ttml-fixer-principal": "recording-lookup-fixture"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] == "completed"
    assert body["result"]["ttml_content"] == "<tt />"

    assert client.get(
        "/api/result-by-recording/never-seen",
        headers={"x-ttml-fixer-principal": "recording-lookup-fixture"},
    ).status_code == 404
