"""R5 cache identity, trust, scope, and bounded-store regressions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


_MODEL_ARTIFACTS = {
    "asr": {
        "id": "org/asr",
        "revision": "a" * 40,
        "tokenizer_id": "org/asr",
        "tokenizer_revision": "a" * 40,
    },
    "aligner": {"id": "org/aligner", "revision": "b" * 40},
    "demucs": {"asset": "https://models.invalid/demucs", "sha256": "c" * 64},
    "mms_fa": {"asset": "https://models.invalid/mms", "sha256": "e" * 64},
}


def _pipeline(**changes):
    config = {
        "runtime": {"device": "cpu", "dtype": "fp32", "align_batch": 1},
        "preprocessing": {"sample_rate": 16000, "resampler": "v1"},
        "language_policy": {"asr": "auto", "fallback": "English", "version": 1},
        "formatter": {"mode": "ranker", "adaptation": "frozen", "version": 1},
        "refiner": {"enabled": True, "window_words": 8, "version": 1},
        "calibrator": {"fitted": False, "state_digest": "default"},
    }
    schema = {"cache_identity": 1, "pipeline": 4, "result": 2}
    models = json.loads(json.dumps(_MODEL_ARTIFACTS))
    base = {
        "schema": schema,
        "configuration": config,
        "models": models,
        "models_resolved": True,
        "device_resolved": True,
        "cacheable": True,
    }
    for key, value in changes.items():
        base[key] = value
    return base


def _source(content_hash="d" * 64, **extra):
    return {
        "provider": "upload",
        "content_sha256": content_hash,
        **extra,
    }


def _identity(**overrides):
    from ttml_fixer.services.cache_identity import verified_output_identity

    args = {
        "kind": "upload",
        "owner": "alice",
        "source_identity": _source(),
        "recording_identity": {
            "spotify_uri": "spotify:track:abc",
            "title": "Song",
            "artists": ["Artist"],
            "duration_ms": 180000,
            "version_tags": [],
        },
        "lyrics": "hello world",
        "sentences": None,
        "source_lines": [{"index": 0, "text": "hello world"}],
        "lyrics_level": "word",
        "locale": "en",
        "pipeline": _pipeline(),
    }
    args.update(overrides)
    return verified_output_identity(**args)


def _trusted_result():
    return {
        "id": "job",
        "status": "completed",
        "ttml_content": "<ttml />",
        "words": [
            {
                "word": "hello",
                "start_ms": 0,
                "end_ms": 400,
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
    }


def test_result_keys_separate_recording_versions():
    from ttml_fixer.services.result_cache import make_key

    common = {
        "spotify_uri": "spotify:track:abc",
        "title": "Song",
        "artists": ["Artist"],
        "duration_ms": 180000,
    }
    base = {**common, "version_tags": []}
    live = {**common, "version_tags": ["live"]}
    remix = {**common, "version_tags": ["remix"]}

    base_key = make_key("Song Artist", "hello world", None, {"pipeline": 2}, base)
    live_key = make_key("Song Artist", "hello world", None, {"pipeline": 2}, live)
    remix_key = make_key("Song Artist", "hello world", None, {"pipeline": 2}, remix)
    assert len({base_key, live_key, remix_key}) == 3


def test_result_key_changes_when_cache_schema_changes():
    from ttml_fixer.services import result_cache

    identity = {"spotify_uri": "spotify:track:abc", "version_tags": ["live"]}
    first = result_cache.make_key("Song", None, None, {"pipeline": 2}, identity)
    original = result_cache._KEY_SCHEMA
    try:
        result_cache._KEY_SCHEMA = original + 1
        second = result_cache.make_key("Song", None, None, {"pipeline": 2}, identity)
    finally:
        result_cache._KEY_SCHEMA = original
    assert first != second


def test_verified_output_key_covers_all_output_affecting_dimensions():
    base = _identity()
    variants = [
        _identity(recording_identity={"spotify_uri": "spotify:track:other"}),
        _identity(recording_identity={"spotify_uri": "spotify:track:abc", "version_tags": ["live"]}),
        _identity(lyrics="hello there"),
        _identity(sentences=[{"text": "hello world", "start_ms": 0, "end_ms": 900}]),
        _identity(source_lines=[{"index": 0, "text": "hello"}, {"index": 1, "text": "world"}]),
        _identity(lyrics_level="line"),
        _identity(locale="ja"),
        _identity(source_identity=_source("f" * 64)),
        _identity(pipeline=_pipeline(configuration={"defaults": {"batch": 2}})),
        _identity(pipeline=_pipeline(models={**_MODEL_ARTIFACTS, "asr": {**_MODEL_ARTIFACTS["asr"], "revision": "f" * 40}})),
        _identity(pipeline=_pipeline(models={**_MODEL_ARTIFACTS, "asr": {**_MODEL_ARTIFACTS["asr"], "tokenizer_revision": "f" * 40}})),
        _identity(pipeline=_pipeline(configuration={"language_policy": {"version": 2}})),
        _identity(pipeline=_pipeline(configuration={"formatter": {"mode": "deterministic", "adaptation": "frozen"}})),
        _identity(pipeline=_pipeline(configuration={"refiner": {"window_words": 6, "version": 2}})),
        _identity(pipeline=_pipeline(configuration={"calibrator": {"state_digest": "fitted-state"}})),
        _identity(pipeline=_pipeline(schema={"cache_identity": 1, "pipeline": 5, "result": 2})),
    ]
    assert base["key_kind"] == "verified_output"
    assert all(item["key"] != base["key"] for item in variants)
    assert all(item["cacheable"] for item in variants)


def test_pre_download_search_key_is_not_a_verified_media_key():
    from ttml_fixer.services.cache_identity import search_request_identity

    common = {
        "owner": "alice",
        "query": "Song Artist",
        "recording_identity": {"spotify_uri": "spotify:track:abc", "version_tags": ["live"]},
        "lyrics": "hello",
        "pipeline": _pipeline(),
    }
    first = search_request_identity(**common, provider_policy={"provider": "ytmusic", "version": 1})
    changed_policy = search_request_identity(**common, provider_policy={"provider": "ytmusic", "version": 2})
    assert first["key_kind"] == "search_request"
    assert first["source_identity"] is None
    assert "content_sha256" not in first["identity"]
    assert first["key"] != changed_policy["key"]

    actual = _identity(
        kind="search",
        source_identity={"provider": "youtube_music", "media_id": "vid-1", "content_sha256": "1" * 64},
    )
    changed_media = _identity(
        kind="search",
        source_identity={"provider": "youtube_music", "media_id": "vid-1", "content_sha256": "2" * 64},
    )
    assert actual["key_kind"] == "verified_output"
    assert actual["key"] != changed_media["key"]


def test_private_scope_is_owner_bound_even_for_same_spotify_uri():
    from ttml_fixer.services.cache_identity import scope_for_owner

    alice = _identity(owner="alice")
    bob = _identity(owner="bob")
    assert alice["identity"]["recording"]["spotify_uri"] == bob["identity"]["recording"]["spotify_uri"]
    assert alice["scope"] != bob["scope"]
    assert alice["key"] != bob["key"]
    private_scope = scope_for_owner(
        "alice", private_input=True, shareable=True, shareability_policy="authorized-v1"
    )
    assert private_scope is not None and private_scope.startswith("owner:")
    assert scope_for_owner(None) is None
    assert _identity(owner=None)["cacheable"] is False


def test_cross_owner_sharing_requires_explicit_nonprivate_authorization():
    from ttml_fixer.services.cache_identity import verified_output_identity

    args = {
        "kind": "search",
        "source_identity": {"provider": "authorized_provider", "content_sha256": "d" * 64},
        "recording_identity": {"spotify_uri": "spotify:track:abc"},
        "pipeline": _pipeline(),
        "shareable": True,
        "shareability_policy": "rights-cleared-catalog-v1",
    }
    alice = verified_output_identity(owner="alice", **args)
    bob = verified_output_identity(owner="bob", **args)
    assert alice["scope"] == bob["scope"]
    assert alice["scope"].startswith("shared:")

    private_alice = verified_output_identity(owner="alice", lyrics="custom", **args)
    private_bob = verified_output_identity(owner="bob", lyrics="custom", **args)
    assert private_alice["scope"] != private_bob["scope"]
    assert private_alice["scope"].startswith("owner:")


def test_non_output_fields_and_secret_paths_do_not_affect_identity(monkeypatch):
    from ttml_fixer.services import cache_identity

    before = cache_identity.pipeline_identity(
        model_artifacts=_MODEL_ARTIFACTS, runtime_device="cpu"
    )
    for name, value in {
        "TTML_FIXER_YTDLP_COOKIE_FILE": "C:/private/cookies.txt",
        "TTML_FIXER_API_TOKEN": "do-not-fingerprint-this",
        "TTML_FIXER_RESULT_CACHE_DIR": "C:/private/cache",
        "TTML_FIXER_MAX_CONCURRENT_JOBS": "12",
        "TTML_FIXER_DOWNLOAD_CONCURRENCY": "9",
        "HF_HUB_CACHE": "C:/private/model-cache",
    }.items():
        monkeypatch.setenv(name, value)
    after = cache_identity.pipeline_identity(
        model_artifacts=_MODEL_ARTIFACTS, runtime_device="cpu"
    )
    assert before == after

    normal = _identity()
    excluded = _identity(
        recording_identity={
            "spotify_uri": "spotify:track:abc",
            "title": "Song",
            "artists": ["Artist"],
            "duration_ms": 180000,
            "version_tags": [],
            "client_playback_offset_ms": 910,
            "cookie_file": "/secret/cookies",
            "queue_priority": 9,
        },
        source_identity=_source(path="/secret/audio.wav", cookie="secret"),
    )
    assert normal["key"] == excluded["key"]
    assert "hello world" not in json.dumps(normal, ensure_ascii=False)


def test_pipeline_identity_tracks_effective_output_defaults_not_raw_env(monkeypatch):
    from ttml_fixer.services import cache_identity

    baseline = cache_identity.pipeline_identity(
        model_artifacts=_MODEL_ARTIFACTS, runtime_device="cpu"
    )
    monkeypatch.setenv("TTML_FIXER_FORMATTER_TARGET_WORDS", "8")
    changed = cache_identity.pipeline_identity(
        model_artifacts=_MODEL_ARTIFACTS, runtime_device="cpu"
    )
    assert baseline["configuration"] != changed["configuration"]


def test_upload_identity_requires_real_sha256_and_is_owner_scoped():
    from ttml_fixer.services.cache_identity import upload_work_identity

    valid = upload_work_identity(
        owner="alice",
        content_sha256="d" * 64,
        pipeline=_pipeline(),
    )
    missing = upload_work_identity(owner="alice", content_sha256=None, pipeline=_pipeline())
    malformed = upload_work_identity(owner="alice", content_sha256="not-a-hash", pipeline=_pipeline())
    assert valid["cacheable"] is True
    assert missing["cacheable"] is False
    assert malformed["cacheable"] is False


def test_cache_trust_rejects_mock_synthetic_degraded_partial_and_unverified():
    from ttml_fixer.services.cache_identity import (
        cache_eligibility,
        cache_rejection_reasons,
    )

    valid = _trusted_result()
    assert cache_eligibility(valid)
    assert cache_rejection_reasons(valid) == []

    invalid_results = []
    invalid_results.append({**valid, "status": "failed"})
    invalid_results.append({**valid, "degraded": ["align"]})
    invalid_results.append({**valid, "non_acoustic": True})
    invalid_results.append({**valid, "provenance": {**valid["provenance"], "mock_mode": True}})
    invalid_results.append({**valid, "provenance": {**valid["provenance"], "synthetic": True}})
    invalid_results.append({**valid, "provenance": {**valid["provenance"], "partial": True}})
    invalid_results.append({**valid, "verification": {"unchecked": 1, "total": 1}})
    invalid_results.append({
        **valid,
        "words": [{**valid["words"][0], "verification_state": "unchecked"}],
    })
    invalid_results.append({**valid, "provenance": {"non_acoustic_output": False}})
    invalid_results.append({**valid, "ttml_content": ""})
    invalid_results.append({**valid, "words": []})
    for result in invalid_results:
        assert not cache_eligibility(result), cache_rejection_reasons(result)


def test_result_cache_round_trip_checks_scope_identity_ttl_and_schema(tmp_path, monkeypatch):
    from ttml_fixer.services import result_cache

    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE", "true")
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE_DIR", str(tmp_path))
    identity = _identity()
    result = _trusted_result()
    key = identity["key"]
    result_cache.put(key, result, scope=identity["scope"], identity=identity, now=100, ttl_s=10)
    assert result_cache.get(key, scope=identity["scope"], identity=identity, now=101) == result
    assert result_cache.get(key, scope="owner:" + "0" * 64, identity=identity, now=101) is None
    assert result_cache.get(key, scope=identity["scope"], identity=identity, now=111) is None

    path = tmp_path / f"{key}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["model_fingerprint"] = "wrong"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert result_cache.get(key, scope=identity["scope"], identity=identity, now=101) is None
    payload["schema"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert result_cache.get(key, scope=identity["scope"], identity=identity, now=101) is None


def test_result_cache_refuses_untrusted_or_identityless_publication(tmp_path, monkeypatch):
    from ttml_fixer.services import result_cache

    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE", "true")
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE_DIR", str(tmp_path))
    identity = _identity()
    key = identity["key"]
    result_cache.put(key, {**_trusted_result(), "non_acoustic": True}, scope=identity["scope"], identity=identity)
    result_cache.put(key, _trusted_result(), scope=identity["scope"])
    forged_source = {**identity, "source_identity": {"content_sha256": "not-a-hash"}}
    result_cache.put(key, _trusted_result(), scope=identity["scope"], identity=forged_source)
    forged_key_value = "0" * 64
    forged_key = {**identity, "key": forged_key_value}
    result_cache.put(forged_key_value, _trusted_result(), scope=identity["scope"], identity=forged_key)
    assert not (tmp_path / f"{key}.json").exists()
    assert not (tmp_path / f"{forged_key_value}.json").exists()


def test_result_cache_prunes_to_count_and_byte_caps(tmp_path, monkeypatch):
    from ttml_fixer.services import result_cache

    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE", "true")
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(result_cache, "_limits", lambda: (1, 100_000, 10_000))
    first = _identity(source_identity=_source("1" * 64))
    second = _identity(source_identity=_source("2" * 64))
    for identity in (first, second):
        result_cache.put(identity["key"], _trusted_result(), scope=identity["scope"], identity=identity)
    assert len(list(tmp_path.glob("[0-9a-f]*.json"))) <= 1


def test_query_only_version_labels_do_not_enable_durable_cache():
    from ttml_fixer.services.pipeline import _cache_recording_identity

    identity = _cache_recording_identity(
        None,
        title="Example Song (Live)",
        artists=["Example Artist"],
    )
    assert identity["version_tags"] == ["live"]
    assert identity["cacheable"] is False


def test_cache_keys_keep_explicit_and_clean_recordings_distinct():
    from ttml_fixer.services.pipeline import _cache_recording_identity
    from ttml_fixer.services.result_cache import make_key

    explicit = _cache_recording_identity(
        None,
        title="Example Song (Explicit)",
        artists=["Example Artist"],
        spotify_uri="spotify:track:versioned",
    )
    clean = _cache_recording_identity(
        None,
        title="Example Song (Clean)",
        artists=["Example Artist"],
        spotify_uri="spotify:track:versioned",
    )
    assert explicit["version_tags"] == ["explicit"]
    assert clean["version_tags"] == ["clean"]
    assert make_key("Example Song", None, None, {}, explicit) != make_key(
        "Example Song", None, None, {}, clean
    )
