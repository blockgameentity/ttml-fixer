"""Canonical cache identity and trust policy (roadmap R5 / §4.2).

This module is intentionally lightweight: it resolves output-affecting policy
without loading models or downloading weights. Cache keys contain hashes of
private lyric inputs, never their text, owner names, secrets, filesystem paths,
or scheduling controls. Search request identities are *not* verified media
identities; completed-output identities require the hash of bytes actually
spooled/downloaded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

CACHE_IDENTITY_SCHEMA = 1
PIPELINE_SCHEMA = 4
PROVIDER_SELECTION_POLICY_VERSION = 1

_ANONYMOUS_OWNERS = frozenset({"", "anonymous", "anon", "guest", "none", "null"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HF_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")

_RECORDING_FIELDS = (
    "spotify_uri",
    "spotify_id",
    "isrc",
    "provider_recording_id",
    "title",
    "artists",
    "album",
    "duration_ms",
    "disc_number",
    "track_number",
    "version_tags",
    "explicit",
)
_SOURCE_FIELDS = (
    "provider",
    "media_id",
    "content_sha256",
    "selected_title",
    "recording_id",
    "spotify_uri",
    "isrc",
    "version_tags",
)


def canonical_json(value: Any) -> str:
    """Canonical strict JSON for all identity digests."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value: Any) -> str:
    """Return a SHA-256 digest of canonical JSON."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _text(value: Any) -> str | None:
    if value is None:
        return None
    normalized = " ".join(str(value).strip().split())
    return normalized or None


def normalize_recording_identity(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only stable recording/version fields; omit cacheability hints."""
    source = value or {}
    out: dict[str, Any] = {}
    for field in _RECORDING_FIELDS:
        item = source.get(field)
        if field in {
            "spotify_uri", "spotify_id", "isrc", "provider_recording_id", "title", "album"
        }:
            normalized = _text(item)
            out[field] = normalized.casefold() if normalized else None
        elif field == "artists":
            out[field] = [str(v).strip().casefold() for v in item or [] if _text(v)]
        elif field == "version_tags":
            out[field] = sorted({str(v).strip().casefold() for v in item or [] if _text(v)})
        elif item is not None:
            out[field] = item
    return out


def scope_for_owner(
    owner: str | None,
    *,
    private_input: bool = True,
    shareable: bool = False,
    shareability_policy: str | None = None,
) -> str | None:
    """Return a pseudonymous owner scope, or ``None`` when ownership is unknown.

    Shared scope requires an explicit authorization decision and a non-empty
    policy/version identifier. A Spotify URI, ISRC, provider ID, or public-looking
    title is never itself authorization to share. Private uploads and custom
    lyrics/sentences always override a shared-source designation.
    """
    owner_value = (owner or "").strip()
    if owner_value.casefold() in _ANONYMOUS_OWNERS:
        return None
    if not private_input and shareable and _text(shareability_policy):
        return "shared:" + digest({"policy": _text(shareability_policy)})
    return "owner:" + hashlib.sha256(owner_value.encode("utf-8")).hexdigest()


def _owner_scope(
    owner: str | None,
    *,
    scope: str | None,
    private_input: bool,
    shareable: bool,
    shareability_policy: str | None,
) -> str | None:
    expected = scope_for_owner(
        owner,
        private_input=private_input,
        shareable=shareable,
        shareability_policy=shareability_policy,
    )
    # A supplied scope is a consistency assertion, never an authorization
    # override. In particular callers cannot smuggle private data into shared
    # scope by passing a hand-constructed string.
    return expected if scope is None or scope == expected else None


def _input_identity(
    *,
    lyrics: str | None,
    sentences: Any,
    source_lines: Any,
    lyrics_level: str | None,
    locale: str | None,
) -> dict[str, Any]:
    # Hashes preserve exact distinctions while avoiding cleartext in key
    # metadata, file names, and cache indexes.
    return {
        "lyrics_sha256": hashlib.sha256((lyrics or "").encode("utf-8")).hexdigest(),
        "sentences_sha256": digest(sentences or []),
        "source_lines_sha256": digest(source_lines or []),
        "lyrics_level": _text(lyrics_level),
        "locale": _text(locale),
    }


def _source_identity(value: Mapping[str, Any] | None) -> dict[str, Any]:
    source = value or {}
    out = {key: source.get(key) for key in _SOURCE_FIELDS if source.get(key) is not None}
    content_hash = out.get("content_sha256")
    if content_hash is not None:
        out["content_sha256"] = str(content_hash).casefold()
    if "version_tags" in out:
        out["version_tags"] = sorted(
            {str(v).strip().casefold() for v in out["version_tags"] or [] if _text(v)}
        )
    return out


def search_request_identity(
    *,
    owner: str | None,
    query: str,
    recording_identity: Mapping[str, Any] | None = None,
    lyrics: str | None = None,
    sentences: Any = None,
    source_lines: Any = None,
    lyrics_level: str | None = None,
    locale: str | None = None,
    provider_policy: Mapping[str, Any] | None = None,
    pipeline: Mapping[str, Any] | None = None,
    scope: str | None = None,
    private_input: bool = True,
    shareable: bool = False,
    shareability_policy: str | None = None,
) -> dict[str, Any]:
    """Build a stable pre-download identity for work coalescing only.

    It deliberately has no media content hash or verified-source assertion.
    Consumers must not treat its key as a completed-result key. The query is
    hashed rather than persisted in this identity envelope.
    """
    owner_scope = _owner_scope(
        owner,
        scope=scope,
        private_input=private_input or bool(lyrics or sentences or source_lines),
        shareable=shareable,
        shareability_policy=shareability_policy,
    )
    source = {
        "request_query_sha256": hashlib.sha256(
            " ".join((query or "").strip().casefold().split()).encode("utf-8")
        ).hexdigest(),
        "recording": normalize_recording_identity(recording_identity),
        "provider_policy": dict(provider_policy or default_provider_policy()),
        "inputs": _input_identity(
            lyrics=lyrics,
            sentences=sentences,
            source_lines=source_lines,
            lyrics_level=lyrics_level,
            locale=locale,
        ),
        "pipeline": dict(pipeline or pipeline_identity()),
    }
    envelope = _identity_envelope("search_request", owner_scope, source, None)
    envelope["cacheable"] = owner_scope is not None and bool(source["pipeline"].get("cacheable"))
    return envelope


def upload_work_identity(
    *,
    owner: str | None,
    content_sha256: str | None,
    recording_identity: Mapping[str, Any] | None = None,
    lyrics: str | None = None,
    sentences: Any = None,
    source_lines: Any = None,
    lyrics_level: str | None = None,
    locale: str | None = None,
    pipeline: Mapping[str, Any] | None = None,
    scope: str | None = None,
    shareable: bool = False,
    shareability_policy: str | None = None,
) -> dict[str, Any]:
    """Build upload work identity using only the hash of actual spooled bytes."""
    return verified_output_identity(
        kind="upload",
        owner=owner,
        source_identity={"provider": "upload", "content_sha256": content_sha256},
        recording_identity=recording_identity,
        lyrics=lyrics,
        sentences=sentences,
        source_lines=source_lines,
        lyrics_level=lyrics_level,
        locale=locale,
        pipeline=pipeline,
        scope=scope,
        shareable=shareable,
        shareability_policy=shareability_policy,
    )


def verified_output_identity(
    *,
    kind: str,
    owner: str | None,
    source_identity: Mapping[str, Any] | None,
    recording_identity: Mapping[str, Any] | None = None,
    lyrics: str | None = None,
    sentences: Any = None,
    source_lines: Any = None,
    lyrics_level: str | None = None,
    locale: str | None = None,
    pipeline: Mapping[str, Any] | None = None,
    scope: str | None = None,
    shareable: bool = False,
    shareability_policy: str | None = None,
) -> dict[str, Any]:
    """Build a completed-output identity after actual source bytes are known.

    Both uploads and searches require a real SHA-256 of the media bytes.
    ``media_id`` is supplementary; it never substitutes for that hash.
    """
    normalized_source = _source_identity(source_identity)
    owner_scope = _owner_scope(
        owner,
        scope=scope,
        private_input=(
            kind == "upload"
            or bool(lyrics or sentences or source_lines)
            or not shareable
        ),
        shareable=shareable,
        shareability_policy=shareability_policy,
    )
    source = {
        "kind": kind,
        "recording": normalize_recording_identity(recording_identity),
        "inputs": _input_identity(
            lyrics=lyrics,
            sentences=sentences,
            source_lines=source_lines,
            lyrics_level=lyrics_level,
            locale=locale,
        ),
        "pipeline": dict(pipeline or pipeline_identity()),
    }
    envelope = _identity_envelope("verified_output", owner_scope, source, normalized_source)
    envelope["cacheable"] = bool(
        kind in {"search", "upload"}
        and owner_scope is not None
        and _SHA256_RE.fullmatch(str(normalized_source.get("content_sha256", "")))
        and source["pipeline"].get("cacheable")
    )
    return envelope


def _identity_envelope(
    key_kind: str,
    scope: str | None,
    identity: dict[str, Any],
    source_identity: dict[str, Any] | None,
) -> dict[str, Any]:
    schema_fingerprint = digest(
        {
            "cache_identity_schema": CACHE_IDENTITY_SCHEMA,
            "pipeline_schema": identity.get("pipeline", {}).get("schema"),
        }
    )
    config_fingerprint = digest(identity.get("pipeline", {}).get("configuration", {}))
    model_fingerprint = digest(identity.get("pipeline", {}).get("models", {}))
    material = {
        "cache_identity_schema": CACHE_IDENTITY_SCHEMA,
        "key_kind": key_kind,
        "scope": scope,
        "identity": identity,
        "source_identity": source_identity,
    }
    return {
        "schema": CACHE_IDENTITY_SCHEMA,
        "key_kind": key_kind,
        "key": digest(material),
        "scope": scope,
        "identity": identity,
        "source_identity": source_identity,
        "schema_fingerprint": schema_fingerprint,
        "config_fingerprint": config_fingerprint,
        "model_fingerprint": model_fingerprint,
    }


def default_provider_policy() -> dict[str, Any]:
    """Versioned, non-secret policy identity for the current media provider."""
    from .. import constants

    return {
        "provider": "youtube_music",
        "selection_policy_version": PROVIDER_SELECTION_POLICY_VERSION,
        "duration_tolerance_pct": constants.DURATION_TOLERANCE_PCT,
        "duration_tolerance_abs_s": constants.DURATION_TOLERANCE_ABS_S,
        "search_duration_min_ratio": 0.5,
        "search_duration_max_ratio": 1.5,
        "search_duration_slack_s": 60.0,
    }


def _hf_cache_root(env: Mapping[str, str]) -> Path:
    explicit = env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    hf_home = env.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _resolve_hf_snapshot(repo_id: str, env: Mapping[str, str]) -> str | None:
    """Resolve the current local ``main`` ref without network access.

    A mutable Hub name is not a cacheable model identity. Only a full immutable
    commit hash present in the local snapshot cache qualifies.
    """
    repo = (repo_id or "").strip()
    if not repo or "\\" in repo or repo.startswith((".", "/", "~")) or ":" in repo:
        return None
    if len(repo.split("/")) != 2 or any(not part for part in repo.split("/")):
        return None
    root = _hf_cache_root(env) / f"models--{repo.replace('/', '--')}"
    try:
        revision = (root / "refs" / "main").read_text(encoding="utf-8").strip().casefold()
    except (OSError, UnicodeError):
        return None
    if not _HF_REVISION_RE.fullmatch(revision) or not (root / "snapshots" / revision).is_dir():
        return None
    return revision


def _file_sha256(path: Path) -> str | None:
    try:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                hasher.update(block)
        return hasher.hexdigest()
    except OSError:
        return None


def model_artifact_identity(
    env: Mapping[str, str] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Expected immutable model/tokenizer identities, resolved from local cache.

    This is safe in the API process: it reads local refs and hashes fixed
    torchaudio assets only; it never loads weights or contacts a model host.
    Tests/workers may inject equivalent ``overrides``.
    """
    if overrides is not None:
        try:
            normalized = json.loads(canonical_json(dict(overrides)))
        except (TypeError, ValueError):
            return {"resolved": False, "artifacts": {"identity": "unresolved"}}
        return {"resolved": _models_resolved(normalized), "artifacts": normalized}

    env = os.environ if env is None else env
    from .. import constants

    asr_revision = _resolve_hf_snapshot(constants.ASR_MODEL_ID, env)
    aligner_revision = _resolve_hf_snapshot(constants.ALIGNER_MODEL_ID, env)
    hub_home = env.get("TORCH_HOME")
    if hub_home:
        hub_dir = Path(hub_home).expanduser() / "hub"
    else:
        cache_home = Path(env.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))).expanduser()
        hub_dir = cache_home / "torch" / "hub"
    demucs_sha = _file_sha256(hub_dir / "torchaudio" / constants.DEMUCS_CACHE_KEY)
    mms_sha = _file_sha256(hub_dir / "checkpoints" / constants.MMS_CACHE_FILENAME)
    artifacts = {
        "asr": {
            "id": constants.ASR_MODEL_ID,
            "revision": asr_revision,
            "tokenizer_id": constants.ASR_MODEL_ID,
            "tokenizer_revision": asr_revision,
        },
        "aligner": {"id": constants.ALIGNER_MODEL_ID, "revision": aligner_revision},
        "demucs": {"asset": constants.DEMUCS_URL, "sha256": demucs_sha},
        "mms_fa": {"asset": constants.MMS_FA_URL, "sha256": mms_sha},
    }
    return {"resolved": _models_resolved(artifacts), "artifacts": artifacts}


def _models_resolved(artifacts: Mapping[str, Any]) -> bool:
    asr = artifacts.get("asr") or {}
    aligner = artifacts.get("aligner") or {}
    demucs = artifacts.get("demucs") or {}
    mms = artifacts.get("mms_fa") or {}
    return bool(
        asr.get("id")
        and _HF_REVISION_RE.fullmatch(str(asr.get("revision", "")))
        and asr.get("tokenizer_id")
        and _HF_REVISION_RE.fullmatch(str(asr.get("tokenizer_revision", "")))
        and aligner.get("id")
        and _HF_REVISION_RE.fullmatch(str(aligner.get("revision", "")))
        and _SHA256_RE.fullmatch(str(demucs.get("sha256", "")))
        and _SHA256_RE.fullmatch(str(mms.get("sha256", "")))
    )


def _line_ranker_identity() -> dict[str, Any]:
    """Return the stable, versioned line-ranker algorithm identity.

    The optional ranker is initialized lazily inside the worker and may hold
    process-local observations. Those runtime details must not split the
    cache key between API and worker processes; the frozen adaptation policy
    and versioned implementation define the output contract instead.
    """
    return {
        "version": 2,
        "algorithm": "xgboost-boundary-ranker-v1",
        "bootstrap_seed": 20260802,
        "adaptation": "frozen",
    }


def pipeline_identity(
    env: Mapping[str, str] | None = None,
    *,
    model_artifacts: Mapping[str, Any] | None = None,
    runtime_device: Any = None,
) -> dict[str, Any]:
    """Canonical output-affecting configuration, model, and schema identity.

    The explicit allowlist is intentional. Cache paths, cookies, credential
    files, provider tokens, queue limits, transfer concurrency, playback
    offsets, and every unknown ``TTML_FIXER_*`` variable are omitted.
    """
    env = os.environ if env is None else env
    from .. import config, constants

    settings = config.resolve_settings(env)
    from ..models import SCHEMA_VERSION
    from .calibration import CALIBRATION_STATE_VERSION, BoundaryCalibrator
    from .formatter import formatter_state

    formatter = {
        **formatter_state(),
        "target_words": constants.formatter_target_words(),
        "min_words": constants.formatter_min_words(),
        "max_words": constants.formatter_max_words(),
        "gap_ms": constants.formatter_gap_ms(),
        "target_chars": constants.formatter_target_chars(),
        "min_chars": constants.formatter_min_chars(),
        "max_chars": constants.formatter_max_chars(),
        "line_ranker": _line_ranker_identity(),
    }
    calibrator = BoundaryCalibrator().state_fingerprint()
    configuration: dict[str, Any] = {
        "runtime": {
            "device_policy": settings.model_device,
            "runtime_device": runtime_device or settings.model_device,
            "dtype": settings.model_dtype,
            "torch_compile": settings.torch_compile,
            "torch_intraop_threads": settings.torch_intraop_threads,
            "torch_interop_threads": settings.torch_interop_threads,
            "demucs_batch": settings.demucs_batch,
            "ctc_batch": settings.ctc_batch,
            "aligner_batch_segments": settings.aligner_batch_segments,
        },
        "preprocessing": {
            "schema": 1,
            "decode_sample_rate": 16000,
            "audio_policy": "load_audio_mono_resample_v1",
            "vocal_separation_required": constants.separate_vocals_enabled(),
            "demucs_sample_rate": constants.DEMUCS_SR,
            "demucs_chunk_seconds": constants.DEMUCS_CHUNK_SECONDS,
            "demucs_overlap_seconds": constants.DEMUCS_OVERLAP_SECONDS,
            "demucs_highpass": constants.STEM_HPF_ENABLED,
            "demucs_highpass_hz": constants.STEM_HPF_CUTOFF_HZ,
        },
        "asr_policy": {
            "model_id": constants.ASR_MODEL_ID,
            "max_new_tokens": constants.ASR_MAX_NEW_TOKENS,
            "target_chunk_seconds": 75.0,
            "max_chunk_seconds": 90.0,
            "chunk_threshold_seconds": 120.0,
            "language_detection": "automatic_v1",
        },
        "alignment_policy": {
            "model_id": constants.ALIGNER_MODEL_ID,
            "max_seconds": constants.ALIGN_MAX_SECONDS,
            "target_chunk_seconds": constants.ALIGN_TARGET_CHUNK_SECONDS,
            "refine_windows": constants.ALIGN_REFINE_WINDOWS,
            "refine_window_words": constants.ALIGN_REFINE_WINDOW_WORDS,
            "refine_pad_ms": constants.ALIGN_REFINE_WINDOW_PAD_MS,
            "batch_max_seconds": constants.align_batch_max_seconds(),
            "fallback_language": constants.ALIGN_FALLBACK_LANGUAGE,
            "language_policy": "qwen_auto_supported_language_map_v1",
            "cross_align": constants.cross_align_enabled(),
            "ctc_emission_delay_ms": constants.CTC_EMISSION_DELAY_MS,
            "ctc_chunk_seconds": constants.CTC_CHUNK_SECONDS,
            "ctc_min_mean_confidence": constants.CTC_MIN_MEAN_CONFIDENCE,
            "separate_vocals": constants.separate_vocals_enabled(),
            "onset_snap": constants.snap_onsets_enabled(),
            "max_snap_ms": constants.MAX_SNAP_MS,
            "snap_gap_widen_ms_per_s": constants.SNAP_GAP_WIDEN_MS_PER_S,
            "snap_gap_widen_ceil_ms": constants.SNAP_GAP_WIDEN_CEIL_MS,
            "spectral_flux": constants.spectral_flux_enabled(),
            "pitch_onsets": constants.pitch_onsets_enabled(),
            "boundary_refinement": constants.boundary_refinement_enabled(),
            "beat_refinement": constants.beat_refinement_enabled(),
            "beat_prior_strength": constants.beat_prior_strength(),
            "beat_max_shift_ms": constants.beat_max_shift_ms(),
            "check_lyrics": constants.check_lyrics_enabled(),
            "skip_dense_refine": constants.skip_dense_refine_enabled(),
            "dense_max_words": constants.dense_max_words(),
            "dense_gap_max_ms": constants.dense_gap_max_ms(),
            "minimum_word_ms": constants.MIN_WORD_MS,
        },
        "lyrics_provider_policy": {
            "enabled": constants.lyrics_providers_enabled(),
            "provider_policy_version": 1,
        },
        "formatter": formatter,
        "calibrator": {
            "schema": CALIBRATION_STATE_VERSION,
            "state": calibrator,
        },
    }
    models = model_artifact_identity(env, overrides=model_artifacts)
    model_resolved = bool(models.get("resolved"))
    # ``auto`` may select a different numerical device per job. Cache reuse is
    # allowed only once the effective device is explicit and fingerprints match.
    device_resolved = runtime_device is not None or settings.model_device in {"cpu", "cuda"}
    return {
        "schema": {
            "cache_identity": CACHE_IDENTITY_SCHEMA,
            "pipeline": PIPELINE_SCHEMA,
            "result": SCHEMA_VERSION,
        },
        "configuration": configuration,
        "models": models["artifacts"],
        "models_resolved": model_resolved,
        "device_resolved": device_resolved,
        "cacheable": model_resolved and device_resolved,
    }


def cache_rejection_reasons(result: Any) -> list[str]:
    """Explain why a result is not trusted for production result caching."""
    # The cache module is stdlib-only and owns the trust gate so it can be
    # loaded by offline workers without importing the FastAPI/model package.
    from .result_cache import cache_rejection_reasons as reject

    return reject(result)


def cache_eligibility(result: Any) -> bool:
    """True only for complete, verified acoustic output safe for production."""
    from .result_cache import cache_eligibility as eligible

    return eligible(result)


__all__ = [
    "CACHE_IDENTITY_SCHEMA",
    "PIPELINE_SCHEMA",
    "PROVIDER_SELECTION_POLICY_VERSION",
    "cache_eligibility",
    "cache_rejection_reasons",
    "canonical_json",
    "default_provider_policy",
    "digest",
    "model_artifact_identity",
    "normalize_recording_identity",
    "pipeline_identity",
    "scope_for_owner",
    "search_request_identity",
    "upload_work_identity",
    "verified_output_identity",
]
