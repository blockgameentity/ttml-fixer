"""Bounded atomic cache for trusted completed pipeline results.

This legacy file-backed cache remains a compatibility path beside the durable
SQLite cache. It is deliberately fail-closed: only a schema-compatible,
non-expired result with verified acoustic evidence and an explicit scoped
identity can be read or written. Corrupt, old, mismatched, private-scope, or
untrusted documents are ordinary misses.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_SCHEMA = 4
_KEY_SCHEMA = 4
_IDENTITY_SCHEMA = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SCOPE_RE = re.compile(r"^(?:owner|shared):[0-9a-f]{64}$")
_MAX_ENTRIES = 200
_MAX_BYTES = 2 * 1024 * 1024 * 1024
_DEFAULT_TTL_S = 30 * 24 * 60 * 60
_RECORDING_INDEX_NAME = "recording_index.json"
_RECORDING_INDEX_SCHEMA = 2
_RECORDING_INDEX_MAX = 500
#: Recording ids are client-supplied identifiers (a provider video id today).
#: Bound them so one caller cannot grow the index with megabyte-long keys.
_MAX_RECORDING_ID_CHARS = 256
_LOCK = threading.RLock()


def cache_enabled() -> bool:
    return os.environ.get("TTML_FIXER_RESULT_CACHE", "true").strip().lower() in {"1", "true", "yes"}


def cache_dir() -> Path:
    raw = os.environ.get("TTML_FIXER_RESULT_CACHE_DIR")
    return Path(raw).expanduser() if raw else Path.home() / ".cache" / "ttml-fixer" / "results"


def _limits() -> tuple[int, int, float]:
    """Read only cache retention/cap settings; all are scheduling-independent."""
    try:
        from .. import config

        resolved = config.resolve_settings()
        return (
            min(_MAX_ENTRIES, int(resolved.cache_entry_count_cap)),
            min(_MAX_BYTES, int(resolved.result_cache_max_bytes)),
            min(_DEFAULT_TTL_S, float(resolved.result_retention_s)),
        )
    except Exception:
        return _MAX_ENTRIES, _MAX_BYTES, _DEFAULT_TTL_S


def _normalise_track(value: str) -> str:
    value = " ".join((value or "").strip().split()).lower()
    if "?" in value:
        value = value.split("?", 1)[0]
    return value.rstrip("/")


def _digest(value: Any) -> str:
    """Digest strict canonical JSON without importing the application package."""
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cache_rejection_reasons(result: Any) -> list[str]:
    """Explain why a result is not trusted for production result caching.

    Kept in this stdlib-only module so offline fault-injection tests and worker
    processes can load the actual cache file without importing the model stack.
    """
    if hasattr(result, "model_dump"):
        try:
            result = result.model_dump(mode="json")
        except Exception:
            return ["invalid_result"]
    if not isinstance(result, Mapping):
        return ["invalid_result"]
    reasons: list[str] = []
    status = getattr(result.get("status"), "value", result.get("status"))
    if status != "completed":
        reasons.append("not_completed")
    if (
        not isinstance(result.get("ttml_content"), str)
        or not result.get("ttml_content", "").strip()
    ):
        reasons.append("missing_ttml")
    if result.get("degraded"):
        reasons.append("degraded")
    if result.get("non_acoustic") is not False:
        reasons.append("non_acoustic_or_unasserted")
    words = result.get("words")
    if not isinstance(words, list) or not words:
        reasons.append("missing_words")
    provenance = result.get("provenance")
    if not isinstance(provenance, Mapping):
        reasons.append("missing_provenance")
        provenance = {}
    if provenance.get("non_acoustic_output") is not False:
        reasons.append("non_acoustic_provenance")
    if provenance.get("acoustic_timing_evidence") != "acoustic":
        reasons.append("missing_acoustic_evidence")
    for marker in (
        "mock",
        "mock_mode",
        "is_mock",
        "synthetic",
        "is_synthetic",
        "partial",
        "is_partial",
        "unverified",
    ):
        if provenance.get(marker) not in (None, False) or result.get(marker) not in (None, False):
            reasons.append(marker)
    verification = result.get("verification")
    if not isinstance(verification, Mapping):
        reasons.append("missing_verification")
    else:
        total = verification.get("total", len(words) if isinstance(words, list) else 0)
        verified = verification.get("verified_agreement", 0)
        if (
            isinstance(total, bool)
            or not isinstance(total, int)
            or isinstance(verified, bool)
            or not isinstance(verified, int)
            or total <= 0
            or verified != total
        ):
            reasons.append("unverified_tokens")
    if isinstance(words, list):
        for word in words:
            if not isinstance(word, Mapping):
                reasons.append("invalid_word")
                break
            if word.get("synthetic") not in (None, False) or word.get("non_acoustic") not in (
                None,
                False,
            ):
                reasons.append("synthetic_word")
                break
            if word.get("verification_state") != "verified_agreement":
                reasons.append("unverified_word")
                break
    return sorted(set(reasons))


def cache_eligibility(result: Any) -> bool:
    """True only for complete, verified acoustic output safe for caching."""
    return not cache_rejection_reasons(result)


def identity_digest(value: Any) -> str:
    """Return the canonical digest used to scope in-memory audio caches."""
    return _digest(value)


def make_key(
    track: str,
    lyrics: str | None,
    sentences: list[dict] | None,
    settings: Any,
    recording_identity: Any = None,
    *,
    scope: str | None = None,
    source_identity: Any = None,
) -> str:
    """Build a scoped key while retaining the legacy call shape.

    Production callers should prefer :mod:`cache_identity`, which provides the
    complete canonical identity envelope. This helper is retained for older
    internal integrations and deterministic tests.
    """
    return _digest(
        {
            "key_schema": _KEY_SCHEMA,
            "scope": scope,
            "track": _normalise_track(track),
            "lyrics_sha256": hashlib.sha256((lyrics or "").encode("utf-8")).hexdigest(),
            "sentences_sha256": _digest(sentences or []),
            "settings": settings,
            "recording_identity": recording_identity,
            "source_identity": source_identity,
        }
    )


def _path(key: str) -> Path:
    return cache_dir() / f"{key}.json"


def _safe_identity(
    identity: Mapping[str, Any] | None,
    *,
    key: str,
    scope: str | None,
) -> dict[str, Any] | None:
    if not isinstance(identity, Mapping) or identity.get("cacheable") is not True:
        return None
    if identity.get("key") != key or identity.get("scope") != scope:
        return None
    if identity.get("schema") != _IDENTITY_SCHEMA or identity.get("key_kind") != "verified_output":
        return None
    if not isinstance(scope, str) or not _SCOPE_RE.fullmatch(scope):
        return None
    source_identity = identity.get("source_identity")
    if not isinstance(source_identity, Mapping) or not _SHA256_RE.fullmatch(
        str(source_identity.get("content_sha256", ""))
    ):
        return None
    payload = identity.get("identity")
    if not isinstance(payload, Mapping) or payload.get("kind") not in {"search", "upload"}:
        return None
    pipeline = payload.get("pipeline")
    if (
        not isinstance(pipeline, Mapping)
        or pipeline.get("cacheable") is not True
        or pipeline.get("models_resolved") is not True
        or pipeline.get("device_resolved") is not True
    ):
        return None
    try:
        expected_key = _digest(
            {
                "cache_identity_schema": _IDENTITY_SCHEMA,
                "key_kind": "verified_output",
                "scope": scope,
                "identity": payload,
                "source_identity": source_identity,
            }
        )
        expected_fingerprints = {
            "schema_fingerprint": _digest(
                {
                    "cache_identity_schema": _IDENTITY_SCHEMA,
                    "pipeline_schema": pipeline.get("schema"),
                }
            ),
            "config_fingerprint": _digest(pipeline.get("configuration", {})),
            "model_fingerprint": _digest(pipeline.get("models", {})),
        }
    except (TypeError, ValueError, OverflowError):
        return None
    if expected_key != key:
        return None
    if any(identity.get(name) != value for name, value in expected_fingerprints.items()):
        return None
    return dict(identity)


def _entry_valid(
    raw: Any,
    key: str,
    *,
    scope: str | None,
    now: float,
    expected_identity: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    if raw.get("schema") != _SCHEMA or raw.get("key") != key or raw.get("status") != "completed":
        return None
    if raw.get("scope") != scope:
        return None
    created_at = raw.get("created_at")
    expires_at = raw.get("expires_at")
    if (
        isinstance(created_at, bool)
        or not isinstance(created_at, (int, float))
        or isinstance(expires_at, bool)
        or not isinstance(expires_at, (int, float))
        or not float(created_at) <= now < float(expires_at)
    ):
        return None
    result = raw.get("result")
    if not isinstance(result, dict) or not cache_eligibility(result):
        return None
    for field in ("schema_fingerprint", "config_fingerprint", "model_fingerprint"):
        expected = expected_identity.get(field) if expected_identity else None
        if expected is not None and raw.get(field) != expected:
            return None
    if raw.get("source_identity") != (expected_identity or {}).get(
        "source_identity", raw.get("source_identity")
    ):
        return None
    return result


def get(
    key: str,
    *,
    scope: str | None = None,
    identity: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Read a trusted result; every validation failure is a cache miss."""
    if not cache_enabled() or not isinstance(key, str) or not _SHA256_RE.fullmatch(key):
        return None
    expected = _safe_identity(identity, key=key, scope=scope) if identity is not None else None
    if identity is not None and expected is None:
        return None
    current = time.time() if now is None else float(now)
    path = _path(key)
    with _LOCK:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            result = _entry_valid(raw, key, scope=scope, now=current, expected_identity=expected)
            if result is None:
                return None
            os.utime(path, None)
            return result
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return None


def _prune(directory: Path, *, now: float | None = None) -> None:
    """Enforce TTL, entry-count, and aggregate-byte caps (LRU first)."""
    ts = time.time() if now is None else float(now)
    max_entries, max_bytes, ttl_s = _limits()
    records: list[tuple[Path, int, int, float]] = []
    for path in directory.glob("*.json"):
        if path.name == _RECORDING_INDEX_NAME or len(path.stem) != 64:
            continue
        try:
            stat = path.stat()
            raw = json.loads(path.read_text(encoding="utf-8"))
            created = raw.get("created_at") if isinstance(raw, dict) else None
            expires = raw.get("expires_at") if isinstance(raw, dict) else None
            if (isinstance(created, (int, float)) and ts >= float(created) + ttl_s) or (
                isinstance(expires, (int, float)) and ts >= float(expires)
            ):
                path.unlink()
                continue
            records.append((path, stat.st_size, stat.st_atime_ns, float(created or 0.0)))
        except (OSError, ValueError, TypeError, OverflowError):
            # Corrupt entries are not served; remove them while pruning.
            with contextlib.suppress(OSError):
                path.unlink()
    records.sort(key=lambda item: item[2], reverse=True)
    total_bytes = 0
    kept = 0
    for path, size, _accessed, _created in records:
        if kept >= max_entries or total_bytes + size > max_bytes:
            with contextlib.suppress(OSError):
                path.unlink()
            continue
        kept += 1
        total_bytes += size


def put(
    key: str,
    result: dict[str, Any],
    *,
    scope: str | None = None,
    identity: Mapping[str, Any] | None = None,
    ttl_s: float | None = None,
    now: float | None = None,
) -> None:
    """Atomically publish a trusted completed result; failures are no-ops.

    Caller-provided ``trusted`` flags are intentionally not accepted. Trust is
    derived from the typed result/evidence, and identity must be a verified
    output identity tied to actual content bytes and an explicit scope.
    """
    if not cache_enabled() or not isinstance(result, dict):
        return
    verified_identity = _safe_identity(identity, key=key, scope=scope)
    if verified_identity is None or not cache_eligibility(result):
        return
    max_entries, max_bytes, configured_ttl = _limits()
    del max_entries, max_bytes
    ttl = configured_ttl if ttl_s is None else min(configured_ttl, max(0.0, float(ttl_s)))
    if ttl <= 0:
        return
    ts = time.time() if now is None else float(now)
    directory = cache_dir()
    with _LOCK:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema": _SCHEMA,
                "key": key,
                "scope": scope,
                "status": "completed",
                "created_at": ts,
                "expires_at": ts + ttl,
                "schema_fingerprint": verified_identity["schema_fingerprint"],
                "config_fingerprint": verified_identity["config_fingerprint"],
                "model_fingerprint": verified_identity["model_fingerprint"],
                "source_identity": verified_identity["source_identity"],
                "result": result,
            }
            fd, temp_name = tempfile.mkstemp(prefix=".result-", suffix=".tmp", dir=str(directory))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(
                        payload, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_name, _path(key))
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(temp_name)
            _prune(directory, now=ts)
        except (OSError, TypeError, ValueError, OverflowError):
            # Caching must never make a successful job fail.
            return


def _index_path() -> Path:
    return cache_dir() / _RECORDING_INDEX_NAME


def _load_recording_index() -> dict[str, dict[str, dict[str, Any]]]:
    """Read the versioned, scoped index; malformed/legacy means empty."""
    try:
        raw = json.loads(_index_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("schema") != _RECORDING_INDEX_SCHEMA:
        return {}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for recording_id, scopes in entries.items():
        if (
            not str(recording_id).strip()
            or len(str(recording_id)) > _MAX_RECORDING_ID_CHARS
            or not isinstance(scopes, dict)
        ):
            continue
        valid: dict[str, dict[str, Any]] = {}
        for scope, entry in scopes.items():
            if (
                isinstance(scope, str)
                and isinstance(entry, dict)
                and isinstance(entry.get("key"), str)
                # Hex only: the key becomes a filename, so anything else must
                # never reach ``_path`` even if the index file is corrupted.
                and _SHA256_RE.fullmatch(entry["key"])
                and isinstance(entry.get("at"), (int, float))
            ):
                valid[scope] = {"key": entry["key"], "at": float(entry["at"])}
        if valid:
            out[str(recording_id)] = valid
    return out


def index_recording(recording_id: str, key: str, *, scope: str | None = None) -> None:
    """Index a result within its exact privacy scope.

    Unscoped/legacy entries may be indexed for diagnostics but are never
    discoverable through the public no-scope lookup. The result itself must
    already exist and be trusted.
    """
    recording_id = (recording_id or "").strip()
    if (
        not cache_enabled()
        or not recording_id
        or not isinstance(key, str)
        or len(key) != 64
        or get(key, scope=scope) is None
    ):
        return
    with _LOCK:
        index = _load_recording_index()
        index.setdefault(recording_id, {})[scope or "unscoped"] = {
            "key": key,
            "at": time.time(),
        }
        if len(index) > _RECORDING_INDEX_MAX:
            ordered = sorted(
                index,
                key=lambda recording: max(
                    (entry["at"] for entry in index[recording].values()), default=0.0
                ),
            )
            for stale in ordered[: len(index) - _RECORDING_INDEX_MAX]:
                del index[stale]
        try:
            directory = cache_dir()
            directory.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=".index-", suffix=".tmp", dir=str(directory))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(
                        {"schema": _RECORDING_INDEX_SCHEMA, "entries": index},
                        handle,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_name, _index_path())
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(temp_name)
        except (OSError, TypeError, ValueError, OverflowError):
            return


def lookup_recording(recording_id: str, *, scope: str | None = None) -> dict[str, Any] | None:
    """Return an exact-scope result; no-scope reads only authorized shared entries."""
    recording_id = (recording_id or "").strip()
    if not cache_enabled() or not recording_id:
        return None
    with _LOCK:
        scopes = _load_recording_index().get(recording_id, {})
    if scope is not None:
        entry = scopes.get(scope)
        return get(entry["key"], scope=scope) if entry else None
    shared = [
        (entry["at"], current_scope, entry["key"])
        for current_scope, entry in scopes.items()
        if current_scope.startswith("shared:")
    ]
    if not shared:
        return None
    _at, shared_scope, key = max(shared)
    return get(key, scope=shared_scope)


__all__ = [
    "cache_dir",
    "cache_eligibility",
    "cache_enabled",
    "cache_rejection_reasons",
    "get",
    "identity_digest",
    "index_recording",
    "lookup_recording",
    "make_key",
    "put",
]
