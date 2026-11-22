"""Regression tests for the cross-cutting API contracts.

These tests intentionally avoid model/provider/alignment internals. They cover
request validation at the HTTP boundary and metadata propagation through the
search wrapper, where a newer backend must remain compatible with plugin
clients.
"""

from __future__ import annotations

import asyncio
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def test_multipart_context_errors_are_client_errors():
    from fastapi import HTTPException

    from ttml_fixer.routes import _parse_track_context

    with pytest.raises(HTTPException) as exc:
        _parse_track_context("not-json")
    assert exc.value.status_code == 400
    assert exc.value.detail == "Invalid track_context JSON"


def test_multipart_sentence_items_must_be_objects():
    from fastapi import HTTPException

    from ttml_fixer.routes import _parse_upload_sentences

    with pytest.raises(HTTPException) as exc:
        _parse_upload_sentences('["not a sentence"]')
    assert exc.value.status_code == 400
    assert exc.value.detail == "Each sentence must be an object"


def test_feedback_requires_explicit_opt_in(monkeypatch):
    from fastapi import HTTPException

    from ttml_fixer import routes

    async def run():
        with pytest.raises(HTTPException) as exc:
            await routes.submit_feedback({"action": "nudge"})
        assert exc.value.status_code == 400
        monkeypatch.setattr(routes, "record_feedback", lambda payload: {"accepted": True})
        return await routes.submit_feedback({"opted_in": True, "action": "nudge"})

    assert asyncio.run(run()) == {"accepted": True}


def test_search_wrapper_preserves_inner_confidence(monkeypatch, tmp_path: Path):
    """The plugin's search path must expose the same sidecar as upload mode."""
    from ttml_fixer.models import ProcessingResult, ProcessingStatus
    from ttml_fixer.services import downloader, pipeline

    audio_path = tmp_path / "downloaded.wav"
    audio_path.write_bytes(b"audio")

    async def fake_download(query, duration_ms, **kwargs):
        return audio_path, 0.01

    async def fake_cleanup(_workdir):
        return None

    async def fake_process(_file_bytes, lyrics, sentences, context=None):
        return ProcessingResult(
            id="inner",
            status=ProcessingStatus.COMPLETED,
            ttml_content="<ttml />",
            confidence={"confidence": 0.91, "scored_words": 2},
            provenance={"source": "test"},
            client_playback_offset_ms=17,
        )

    monkeypatch.setattr(pipeline.result_cache, "get", lambda _key: None)
    monkeypatch.setattr(pipeline.result_cache, "put", lambda *_args: None)
    monkeypatch.setattr(pipeline, "process_audio", fake_process)
    monkeypatch.setattr(downloader, "download_and_verify", fake_download)
    monkeypatch.setattr(downloader, "cleanup_dir", fake_cleanup)

    async def run():
        result = await pipeline.process_from_search("track", lyrics="hello")
        for _ in range(100):
            if result.status in (ProcessingStatus.COMPLETED, ProcessingStatus.FAILED):
                break
            await asyncio.sleep(0.01)
        return result

    result = asyncio.run(run())
    assert result.status == ProcessingStatus.COMPLETED
    assert result.confidence == {"confidence": 0.91, "scored_words": 2}
    assert result.provenance["source"] == "test"
    assert result.provenance["source_identity"]["provider"] == "youtube_music"
    assert result.provenance["source_identity"]["content_sha256"]
    assert result.client_playback_offset_ms == 17


def test_search_cache_hit_hydrates_status_and_words_before_serialization(monkeypatch, tmp_path: Path):
    from ttml_fixer.models import ProcessingStatus, TrackContext, WordTiming
    from ttml_fixer.services import downloader, pipeline

    audio_path = tmp_path / "cached-source.wav"
    audio_path.write_bytes(b"verified-audio")
    cached = {
        "id": "cached",
        "status": "completed",
        "ttml_content": "<ttml />",
        "words": [
            {
                "word": "hello",
                "start_ms": 0,
                "end_ms": 500,
                "verification_state": "verified_agreement",
            }
        ],
        "degraded": [],
        "non_acoustic": False,
        "provenance": {
            "non_acoustic_output": False,
            "acoustic_timing_evidence": "acoustic",
        },
        "verification": {"verified_agreement": 1, "total": 1},
        "timings_ms": {"asr": 1234, "align": 567},
    }
    pipeline_id = {
        "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
        "configuration": {"effective": "test"},
        "models": {"pinned": "test-revision"},
        "cacheable": True,
    }
    monkeypatch.setattr(
        pipeline.cache_identity_mod,
        "pipeline_identity",
        lambda **_kwargs: pipeline_id,
    )
    monkeypatch.setattr(pipeline.result_cache, "get", lambda _key, **_kwargs: cached)
    monkeypatch.setattr(pipeline.result_cache, "index_recording", lambda *_args, **_kwargs: None)

    async def fake_download(_query, _duration, **_kwargs):
        return audio_path, 0.01

    async def fake_cleanup(_workdir):
        return None

    monkeypatch.setattr(downloader, "download_and_verify", fake_download)
    monkeypatch.setattr(downloader, "cleanup_dir", fake_cleanup)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        async def run():
            result = await pipeline.process_from_search(
                "track",
                lyrics="hello",
                principal="alice",
                context=TrackContext.model_validate(
                    {
                        "spotifyUri": "spotify:track:cache",
                        "title": "track",
                        "artists": ["artist"],
                        "durationMs": 1000,
                        "clientPlaybackOffsetMs": 73,
                    }
                ),
            )
            for _ in range(100):
                if result.status in (ProcessingStatus.COMPLETED, ProcessingStatus.FAILED):
                    break
                await asyncio.sleep(0.01)
            return result, result.model_dump(mode="json")

        result, serialized = asyncio.run(run())

    assert result.status is ProcessingStatus.COMPLETED
    assert isinstance(result.words[0], WordTiming)
    assert serialized["words"][0]["word"] == "hello"
    assert result.client_playback_offset_ms == 73
    assert set(result.timings_ms) <= {"download", "cache_lookup"}
    assert result.provenance["source_identity"]["content_sha256"]
    assert not any("Pydantic serializer warnings" in str(item.message) for item in caught)


def test_search_request_forwards_explicit_version_tags(monkeypatch):
    from ttml_fixer import routes
    from ttml_fixer.models import ProcessingResult, ProcessingStatus

    captured = {}

    async def fake_process(**kwargs):
        captured.update(kwargs)
        return ProcessingResult(id="version-job", status=ProcessingStatus.DOWNLOADING)

    monkeypatch.setattr(routes, "process_from_search", fake_process)

    response = asyncio.run(
        routes.sync_from_search(
            routes.SyncFromSearchRequest(
                title="Song",
                artist="Artist",
                duration_ms=180000,
                spotify_uri="spotify:track:version",
                versionTags=["live"],
            )
        )
    )

    assert getattr(response, "id", None) == "version-job"
    assert captured["version_tags"] == ["live"]


def test_search_request_passes_track_metadata(monkeypatch):
    from ttml_fixer import routes
    from ttml_fixer.models import ProcessingResult, ProcessingStatus

    captured = {}

    async def fake_process(**kwargs):
        captured.update(kwargs)
        return ProcessingResult(
            id="metadata-job",
            status=ProcessingStatus.DOWNLOADING,
        )

    monkeypatch.setattr(routes, "process_from_search", fake_process)

    async def run():
        return await routes.sync_from_search(
            routes.SyncFromSearchRequest(
                title="One More Time",
                artist="Daft Punk",
                artists=["Daft Punk", "Pharrell Williams"],
                album="Discovery",
                duration_ms=320000,
                spotify_uri="spotify:track:abc",
            )
        )

    response = asyncio.run(run())
    assert getattr(response, "id", None) == "metadata-job"
    assert captured["title"] == "One More Time"
    assert captured["artist"] == "Daft Punk"
    assert captured["artists"] == ["Daft Punk", "Pharrell Williams"]
    assert captured["album"] == "Discovery"
    assert captured["duration_ms"] == 320000
    assert captured["spotify_uri"] == "spotify:track:abc"
