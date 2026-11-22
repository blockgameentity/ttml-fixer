"""Durable transactional job store (roadmap R2, §4.1).

Stdlib-only (``sqlite3`` plus helpers): this module must import and run with
the offline test guard armed and must never pull in torch, numpy, or any
model stack.  Large payloads (audio, tensors) never enter database rows —
only opaque artifact references, hashes, and bounded metadata are stored.

The store separates **client requests** (``jobs``) from **compute work**
(``work_items``):

* ``jobs`` — public random ID, owner/principal, work ID, requested
  presentation, timestamps, cancellation/expiry, safe errors.  Every read is
  owner-checked: one request never grants access to another user's request.
* ``work_items`` — scope, deterministic request/work key, normalized inputs
  or artifact references, phase, attempts, lease owner/expiry, fencing
  generation, result reference.  A partial unique index guarantees at most
  one *live* item per ``(scope, work_key)``; duplicates join the live item.
* ``cache_entries`` — scoped output key, schema/config/model fingerprints,
  verified source identity, artifact reference/checksum, size, timestamps.
* ``artifacts`` — reference rows for filesystem objects owned by
  ``services/artifact_store.py`` (registered by that module after a durable
  ``put_stream``).  This store owns the table; the filesystem module never
  imports this one — coordination happens through :class:`ArtifactRef`
  values and the four artifact methods below.

Execution semantics (§4.1):

* Transactional claims; a second worker without the single-host worker lock
  cannot claim anything (:class:`WorkerLockError`).
* Lease renewal/heartbeat; stale leases are reclaimed with **bounded
  attempts** (``work_max_attempts``, initially 2 execution attempts).
* A **fencing generation** is bumped on every claim/takeover; a stale attempt
  cannot publish a result after replacement (:class:`StaleFencingError`).
* At-least-once execution with **idempotent completion**: re-completing the
  same completed work with the same result is accepted.
* Admission acknowledgement is only returned after the request, its input
  artifact reference (when supplied), and queue admission are durable — all
  in one transaction.

Writes run through :class:`ttml_fixer.services.db.DatabaseExecutor` (one
dedicated thread, one connection, bounded queue) so they never block an ASGI
event loop when called via ``asyncio.to_thread`` / ``submit``.  No store
transaction ever spans IO or inference: the API only accepts/returns opaque
references, so callers *cannot* hold a write transaction open during
downloads, decoding, model loading, or inference.

Public status strings stay the seven legacy values (``pending``,
``downloading``, ``transcribing``, ``aligning``, ``formatting``,
``completed``, ``failed``); richer queue/cancellation/timeout states live in
``internal_state`` and the additive ``terminal_reason`` field.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import Any, Protocol

from ttml_fixer.services.db import DatabaseExecutor, migrate
from ttml_fixer.services.db import connect as _connect

__all__ = [
    "INTERNAL_JOB_STATES",
    "PHASES",
    "PUBLIC_STATUSES",
    "TERMINAL_JOB_STATES",
    "WORKER_LOCK_NAME",
    "WORK_STATES",
    "Admission",
    "AdmissionQuotaError",
    "ArtifactNotRegistered",
    "ArtifactRef",
    "CacheEntryRecord",
    "ClaimedWork",
    "DownloadBackoffError",
    "InputArtifactMissing",
    "JobRecord",
    "JobStore",
    "JobStoreError",
    "PrincipalQuotaExceeded",
    "PruneReport",
    "QueueCapacityExceeded",
    "RateLimitDecision",
    "ReconcileReport",
    "StaleFencingError",
    "SubscriberLimitExceeded",
    "WorkRecord",
    "WorkerLock",
    "WorkerLockError",
    "safe_error",
]

# ---------------------------------------------------------------------------
# Public and internal state vocabularies
# ---------------------------------------------------------------------------

#: The seven legacy public status strings (must stay compatible).
PUBLIC_STATUSES: tuple[str, ...] = (
    "pending",
    "downloading",
    "transcribing",
    "aligning",
    "formatting",
    "completed",
    "failed",
)

#: Richer per-job states, stored separately from the public status string.
INTERNAL_JOB_STATES: tuple[str, ...] = (
    "admitted",
    "queued",
    "running",
    "completed",
    "failed",
    "cancelled",
    "expired",
)

#: Job states that never change again.
TERMINAL_JOB_STATES: frozenset[str] = frozenset(
    {"completed", "failed", "cancelled", "expired"}
)

#: Compute-work lifecycle states.
WORK_STATES: tuple[str, ...] = (
    "queued",
    "claimed",
    "running",
    "publishing",
    "done",
    "failed",
    "cancelled",
    "expired",
)

#: Live (non-terminal) work states covered by the unique live index.
LIVE_WORK_STATES: frozenset[str] = frozenset(
    {"queued", "claimed", "running", "publishing"}
)

#: Processing phases mirroring the legacy progress vocabulary.
PHASES: tuple[str, ...] = (
    "pending",
    "downloading",
    "transcribing",
    "aligning",
    "formatting",
    "publishing",
)

#: Phase -> public status.  ``publishing`` reports as ``formatting`` because
#: the public vocabulary has no publishing state (additive-only contract).
_PUBLIC_STATUS_BY_PHASE: dict[str, str] = {
    "pending": "pending",
    "downloading": "downloading",
    "transcribing": "transcribing",
    "aligning": "aligning",
    "formatting": "formatting",
    "publishing": "formatting",
}

#: Name of the single-host worker ownership lock row.
WORKER_LOCK_NAME = "inference-worker"

#: Stored error strings are truncated to this many characters.
MAX_ERROR_LENGTH = 500
#: Transient search failures may suppress repeat downloads only briefly.
MAX_NEGATIVE_CACHE_TTL_S = 300.0
DEFAULT_NEGATIVE_CACHE_TTL_S = 30.0
_NEGATIVE_CACHE_PREFIX = "__negative_download__:"

_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(cookie|token|secret|password|passwd|credential|api[_-]?key|authorization)"
    r"(\s*[:=]\s*)(\S+)"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def safe_error(text: object) -> str:
    """Sanitise an error message before it is stored or logged.

    Redacts secret-looking ``name=value`` / ``name: value`` assignments,
    strips control characters, collapses whitespace, and bounds the length —
    stored errors must never leak credentials or paths that embed secrets.
    """
    raw = "" if text is None else str(text)
    redacted = _SECRET_ASSIGNMENT_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}<redacted>", raw
    )
    cleaned = " ".join(_CONTROL_CHARS_RE.sub(" ", redacted).split())
    return cleaned[:MAX_ERROR_LENGTH]


# ---------------------------------------------------------------------------
# Records and protocols (plain dataclasses; no pydantic in store modules)
# ---------------------------------------------------------------------------


class ArtifactRefLike(Protocol):
    """Structural type accepted wherever an artifact reference is expected."""

    id: str
    path_token: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ArtifactRef:
    """Opaque reference to a spool file (shared shape with artifact_store).

    ``path_token`` is spool-root relative and never interpreted as a path by
    this layer.  Foreign records with the same attribute names (for example
    ``artifact_store.ArtifactRef``) and plain ``(id, path_token, sha256,
    size)`` tuples are accepted everywhere a reference is expected.
    """

    id: str
    path_token: str
    sha256: str
    size: int
    kind: str = "input"


def _coerce_ref(ref: ArtifactRef | ArtifactRefLike | tuple) -> ArtifactRef:
    """Normalise a foreign record/tuple into :class:`ArtifactRef`."""
    if isinstance(ref, ArtifactRef):
        return ref
    if isinstance(ref, tuple):
        if len(ref) == 4:
            ref_id, path_token, sha256, size = ref
            return ArtifactRef(str(ref_id), str(path_token), str(sha256), int(size))
        if len(ref) == 5:
            ref_id, path_token, sha256, size, kind = ref
            return ArtifactRef(
                str(ref_id), str(path_token), str(sha256), int(size), str(kind)
            )
        raise TypeError(f"artifact tuple must have 4 or 5 items, got {len(ref)}")
    try:
        return ArtifactRef(
            str(ref.id),
            str(ref.path_token),
            str(ref.sha256),
            int(ref.size),
            str(getattr(ref, "kind", "input")),
        )
    except AttributeError as exc:
        raise TypeError(
            f"unsupported artifact reference type: {type(ref).__name__}"
        ) from exc


@dataclass(frozen=True)
class JobRecord:
    """One client request row (public view; owner-checked reads)."""

    id: str
    owner: str
    work_id: str | None
    presentation: dict
    status: str
    internal_state: str
    terminal_reason: str | None
    error: str | None
    input_artifact_id: str | None
    result_artifact_id: str | None
    created_at: float
    updated_at: float
    started_at: float | None
    finished_at: float | None
    expires_at: float | None
    cancelled_at: float | None

    @property
    def is_terminal(self) -> bool:
        return self.internal_state in TERMINAL_JOB_STATES


@dataclass(frozen=True)
class WorkRecord:
    """One compute-work row."""

    id: str
    scope: str
    work_key: str
    request_key: str
    phase: str
    state: str
    attempts: int
    max_attempts: int
    lease_owner: str | None
    lease_expires_at: float | None
    fencing_generation: int
    normalized_inputs: dict
    input_artifact_id: str | None
    result_artifact_id: str | None
    result_ref: str | None
    error: str | None
    terminal_reason: str | None
    created_at: float
    updated_at: float
    started_at: float | None
    finished_at: float | None
    expires_at: float | None


@dataclass(frozen=True)
class CacheEntryRecord:
    """One verified result-cache metadata row."""

    id: int
    scope: str
    output_key: str
    schema_fingerprint: str
    config_fingerprint: str
    model_fingerprint: str
    source_identity: str
    artifact_id: str | None
    checksum: str
    size_bytes: int
    state: str
    created_at: float
    accessed_at: float
    expires_at: float | None


@dataclass(frozen=True)
class Admission:
    """Result of a durable admission transaction."""

    job_id: str
    work_id: str | None
    work_created: bool
    status: str
    internal_state: str
    cache_hit: bool = False
    cache_entry: CacheEntryRecord | None = None


@dataclass(frozen=True)
class ClaimedWork:
    """A work item claimed by a worker under a fencing generation."""

    work: WorkRecord
    fencing_generation: int

    @property
    def work_id(self) -> str:
        return self.work.id


@dataclass(frozen=True)
class WorkerLock:
    """The single-host worker ownership lock row."""

    name: str
    owner: str
    fencing_generation: int
    acquired_at: float
    heartbeat_at: float
    expires_at: float

    def is_live(self, now: float) -> bool:
        return self.expires_at > now


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of one fixed-window rate-limit probe."""

    allowed: bool
    bucket: str
    count: int
    limit: int
    retry_after_s: float
    reset_at: float


@dataclass(frozen=True)
class ReconcileReport:
    """What startup/maintenance reconciliation changed (dry-run safe)."""

    requeued: tuple[str, ...] = ()
    failed_attempts_exhausted: tuple[str, ...] = ()
    failed_processing_deadline: tuple[str, ...] = ()
    finalized_publications: tuple[str, ...] = ()
    failed_publications: tuple[str, ...] = ()
    input_missing: tuple[str, ...] = ()
    expired_jobs: tuple[str, ...] = ()
    expired_work: tuple[str, ...] = ()
    closed_orphan_jobs: tuple[str, ...] = ()
    published_artifacts: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        return sum(
            len(items)
            for items in (
                self.requeued,
                self.failed_attempts_exhausted,
                self.failed_processing_deadline,
                self.finalized_publications,
                self.failed_publications,
                self.input_missing,
                self.expired_jobs,
                self.expired_work,
                self.closed_orphan_jobs,
                self.published_artifacts,
            )
        )


@dataclass(frozen=True)
class PruneReport:
    """What retention/limit pruning deleted or marked (dry-run safe)."""

    deleted_jobs: tuple[str, ...] = ()
    deleted_work_items: tuple[str, ...] = ()
    deleted_cache_entries: tuple[int, ...] = ()
    sweepable_artifacts: tuple[ArtifactRef, ...] = ()
    deleted_artifacts: tuple[str, ...] = ()
    deleted_rate_limits: int = 0


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class JobStoreError(RuntimeError):
    """Base class for job-store contract violations."""


class StaleFencingError(JobStoreError):
    """A stale attempt tried to publish/modify work it no longer owns."""


class WorkerLockError(JobStoreError):
    """The acting worker does not hold the single-host worker lock."""


class InputArtifactMissing(JobStoreError):
    """Admission referenced an input artifact that is not registered."""


class ArtifactNotRegistered(JobStoreError):
    """A referenced artifact row does not exist."""


class AdmissionQuotaError(JobStoreError):
    """Base class for atomic admission-quota rejections.

    Raised *inside* the admission transaction (``admit_job``) so a rejected
    request never creates a job/work row and concurrent racers cannot both
    pass the same check.  Callers map these to structured HTTP rejections
    (429/503 with ``Retry-After``); the messages here are internal and must
    stay free of secrets.
    """


class DownloadBackoffError(AdmissionQuotaError):
    """A recent transient search download failure is still in short backoff."""

    def __init__(self, retry_after_s: float) -> None:
        self.retry_after_s = max(0.0, float(retry_after_s))
        super().__init__("a transient media download recently failed")


class PrincipalQuotaExceeded(AdmissionQuotaError):
    """The principal already has the configured active queued-or-running jobs."""


class QueueCapacityExceeded(AdmissionQuotaError):
    """The global queue of unique work is at the configured bound."""


class SubscriberLimitExceeded(AdmissionQuotaError):
    """The global active request/subscriber metadata bound was reached."""


# ---------------------------------------------------------------------------
# Row mapping helpers
# ---------------------------------------------------------------------------


def _job_from_row(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        id=row["id"],
        owner=row["owner"],
        work_id=row["work_id"],
        presentation=_loads_dict(row["presentation"]),
        status=row["status"],
        internal_state=row["internal_state"],
        terminal_reason=row["terminal_reason"],
        error=row["error"],
        input_artifact_id=row["input_artifact_id"],
        result_artifact_id=row["result_artifact_id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        expires_at=row["expires_at"],
        cancelled_at=row["cancelled_at"],
    )


def _work_from_row(row: sqlite3.Row) -> WorkRecord:
    return WorkRecord(
        id=row["id"],
        scope=row["scope"],
        work_key=row["work_key"],
        request_key=row["request_key"],
        phase=row["phase"],
        state=row["state"],
        attempts=row["attempts"],
        max_attempts=row["max_attempts"],
        lease_owner=row["lease_owner"],
        lease_expires_at=row["lease_expires_at"],
        fencing_generation=row["fencing_generation"],
        normalized_inputs=_loads_dict(row["normalized_inputs"]),
        input_artifact_id=row["input_artifact_id"],
        result_artifact_id=row["result_artifact_id"],
        result_ref=row["result_ref"],
        error=row["error"],
        terminal_reason=row["terminal_reason"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        expires_at=row["expires_at"],
    )


def _cache_from_row(row: sqlite3.Row) -> CacheEntryRecord:
    return CacheEntryRecord(
        id=row["id"],
        scope=row["scope"],
        output_key=row["output_key"],
        schema_fingerprint=row["schema_fingerprint"],
        config_fingerprint=row["config_fingerprint"],
        model_fingerprint=row["model_fingerprint"],
        source_identity=row["source_identity"],
        artifact_id=row["artifact_id"],
        checksum=row["checksum"],
        size_bytes=row["size_bytes"],
        state=row["state"],
        created_at=row["created_at"],
        accessed_at=row["accessed_at"],
        expires_at=row["expires_at"],
    )


def _ref_from_row(row: sqlite3.Row) -> ArtifactRef:
    return ArtifactRef(
        id=row["id"],
        path_token=row["path_token"],
        sha256=row["sha256"],
        size=row["size_bytes"],
        kind=row["kind"],
    )


def _loads_dict(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _dump(value: Mapping | None) -> str:
    return json.dumps(dict(value or {}), ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# JobStore
# ---------------------------------------------------------------------------


class JobStore:
    """Transactional durable jobs/work/cache/artifacts over SQLite.

    Args:
        db_path: SQLite database file (created with its parent directory).
        clock: Zero-arg callable returning unix seconds (pass
            ``FakeClock.time`` in tests for deterministic TTL/expiry).
        limits below: ``None`` resolves the value from
            :mod:`ttml_fixer.config` (the single source of limits/paths);
            tests inject explicit values.  See the config module for the
            environment names and bounds.
    """

    def __init__(
        self,
        db_path: str,
        *,
        clock: Callable[[], float] | None = None,
        lease_ttl_s: float | None = None,
        max_attempts: int | None = None,
        worker_lock_ttl_s: float | None = None,
        queue_wait_deadline_s: float | None = None,
        processing_deadline_s: float | None = None,
        job_retention_s: float | None = None,
        result_retention_s: float | None = None,
        cache_count_cap: int | None = None,
        cache_byte_cap: int | None = None,
        sweep_grace_s: float | None = None,
        executor: DatabaseExecutor | None = None,
        run_migrations: bool = True,
    ) -> None:
        from pathlib import Path

        self._db_path = Path(db_path).expanduser()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._time: Callable[[], float] = clock if clock is not None else time.time

        resolved = _resolve_limit_defaults(
            lease_ttl_s=lease_ttl_s,
            max_attempts=max_attempts,
            worker_lock_ttl_s=worker_lock_ttl_s,
            queue_wait_deadline_s=queue_wait_deadline_s,
            processing_deadline_s=processing_deadline_s,
            job_retention_s=job_retention_s,
            result_retention_s=result_retention_s,
            cache_count_cap=cache_count_cap,
            cache_byte_cap=cache_byte_cap,
            sweep_grace_s=sweep_grace_s,
        )
        self.lease_ttl_s = float(resolved["lease_ttl_s"])
        self.max_attempts = int(resolved["max_attempts"])
        self.worker_lock_ttl_s = float(resolved["worker_lock_ttl_s"])
        self.queue_wait_deadline_s = float(resolved["queue_wait_deadline_s"])
        self.processing_deadline_s = float(resolved["processing_deadline_s"])
        self.job_retention_s = float(resolved["job_retention_s"])
        self.result_retention_s = float(resolved["result_retention_s"])
        self.cache_count_cap = int(resolved["cache_count_cap"])
        self.cache_byte_cap = int(resolved["cache_byte_cap"])
        self.sweep_grace_s = float(resolved["sweep_grace_s"])

        self._owns_executor = executor is None
        self._executor = executor or DatabaseExecutor(
            lambda: _connect(self._db_path)
        )
        self.schema_version: int = 0
        if run_migrations:
            self.schema_version = self._executor.run(migrate)

    # -- lifecycle ---------------------------------------------------------

    @property
    def db_path(self) -> str:
        return str(self._db_path)

    def close(self) -> None:
        """Shut down the owned database executor (bounded)."""
        if self._owns_executor:
            self._executor.close()

    def __enter__(self) -> JobStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _now(self) -> float:
        return float(self._time())

    def _put_cache_entry_conn(
        self,
        conn: sqlite3.Connection,
        *,
        metadata: Mapping,
        artifact_id: str,
        now: float,
    ) -> None:
        """Insert a trusted cache record in the caller's publication transaction.

        The worker/service must already have validated the completed result's
        provenance. Artifact checksum, size, and reference are derived from its
        registered DB row here so they cannot disagree with the published file.
        """
        scope = metadata.get("scope")
        output_key = metadata.get("output_key")
        schema_fingerprint = metadata.get("schema_fingerprint")
        config_fingerprint = metadata.get("config_fingerprint")
        model_fingerprint = metadata.get("model_fingerprint")
        if (
            not isinstance(scope, str)
            or not scope.strip()
            or not isinstance(output_key, str)
            or not output_key.strip()
            or not isinstance(schema_fingerprint, str)
            or not schema_fingerprint.strip()
            or not isinstance(config_fingerprint, str)
            or not config_fingerprint.strip()
            or not isinstance(model_fingerprint, str)
            or not model_fingerprint.strip()
        ):
            raise JobStoreError("cache publication is missing a scoped identity fingerprint")
        if len(scope) > 256 or len(output_key) > 512:
            raise JobStoreError("cache publication identity exceeds its metadata bound")
        source_identity = metadata.get("source_identity")
        if isinstance(source_identity, str):
            try:
                source_identity = json.loads(source_identity)
            except ValueError as exc:
                raise JobStoreError("cache source identity is not valid JSON") from exc
        if not isinstance(source_identity, Mapping):
            raise JobStoreError("cache publication requires verified source identity")
        actual_source = source_identity.get("source_identity", source_identity)
        content_sha256 = (
            actual_source.get("content_sha256")
            if isinstance(actual_source, Mapping)
            else None
        )
        if not isinstance(content_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", content_sha256
        ):
            raise JobStoreError("cache source identity has no verified content hash")
        ttl = float(metadata.get("ttl_s", self.result_retention_s))
        if not math.isfinite(ttl) or ttl <= 0:
            raise JobStoreError("cache TTL must be finite and positive")
        ttl = min(ttl, self.result_retention_s, 365.0 * 24 * 60 * 60)
        artifact = conn.execute(
            "SELECT * FROM artifacts WHERE id = ? AND state != 'deleted'",
            (artifact_id,),
        ).fetchone()
        if artifact is None:
            raise ArtifactNotRegistered(f"cache result artifact {artifact_id} is not registered")
        if str(artifact["kind"]).startswith("mock"):
            raise JobStoreError("mock artifacts cannot be trusted cache results")

        lookup_keys: list[str] = [str(output_key)]
        raw_aliases = metadata.get("lookup_keys", ())
        if raw_aliases is not None:
            if not isinstance(raw_aliases, (list, tuple)) or len(raw_aliases) > 8:
                raise JobStoreError("cache lookup aliases exceed their metadata bound")
            for alias in raw_aliases:
                if not isinstance(alias, str) or not alias.strip() or len(alias) > 512:
                    raise JobStoreError("cache lookup alias is invalid")
                if alias not in lookup_keys:
                    lookup_keys.append(alias)
        identity_json = _dump(source_identity)
        for key in lookup_keys:
            conn.execute(
                "INSERT INTO cache_entries"
                " (scope, output_key, schema_fingerprint, config_fingerprint,"
                "  model_fingerprint, source_identity, artifact_id, checksum,"
                "  size_bytes, state, created_at, accessed_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'verified', ?, ?, ?)"
                " ON CONFLICT(scope, output_key) DO UPDATE SET"
                "  schema_fingerprint = excluded.schema_fingerprint,"
                "  config_fingerprint = excluded.config_fingerprint,"
                "  model_fingerprint = excluded.model_fingerprint,"
                "  source_identity = excluded.source_identity,"
                "  artifact_id = excluded.artifact_id, checksum = excluded.checksum,"
                "  size_bytes = excluded.size_bytes, state = 'verified',"
                "  created_at = excluded.created_at, accessed_at = excluded.accessed_at,"
                "  expires_at = excluded.expires_at",
                (
                    scope,
                    key,
                    schema_fingerprint,
                    config_fingerprint,
                    model_fingerprint,
                    identity_json,
                    artifact_id,
                    artifact["sha256"],
                    int(artifact["size_bytes"]),
                    now,
                    now,
                    now + ttl,
                ),
            )

    # -- artifacts (interface used by services/artifact_store.py) ----------

    def register_artifact(
        self,
        ref: ArtifactRef | ArtifactRefLike | tuple,
        *,
        now: float | None = None,
        expires_at: float | None = None,
    ) -> ArtifactRef:
        """Register a spool artifact reference (idempotent).

        Called by the artifact filesystem module **after** its ``put_stream``
        has flushed and atomically renamed the file; a crash before this call
        leaves an unreferenced file that ``sweep`` reclaims after the grace
        period.  Re-registering the same id with identical values is a no-op.
        """
        artifact = _coerce_ref(ref)
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> ArtifactRef:
            existing = conn.execute(
                "SELECT * FROM artifacts WHERE id = ?", (artifact.id,)
            ).fetchone()
            if existing is not None:
                if (
                    existing["path_token"] != artifact.path_token
                    or existing["sha256"] != artifact.sha256
                    or existing["size_bytes"] != artifact.size
                ):
                    raise JobStoreError(
                        f"artifact {artifact.id} already registered with "
                        "different identity"
                    )
                return artifact
            conn.execute(
                "INSERT INTO artifacts"
                " (id, path_token, sha256, size_bytes, kind, state,"
                "  created_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, 'registered', ?, ?)",
                (
                    artifact.id,
                    artifact.path_token,
                    artifact.sha256,
                    artifact.size,
                    artifact.kind,
                    ts,
                    expires_at,
                ),
            )
            return artifact

        return self._executor.run_tx(_tx)

    def iter_artifact_refs(self) -> Iterator[ArtifactRef]:
        """All registered artifact references (materialised iterator).

        The artifact module's ``sweep(known_refs=...)`` accepts this iterable;
        rows are matched there by ``path_token``.
        """

        def _tx(conn: sqlite3.Connection) -> list[ArtifactRef]:
            rows = conn.execute("SELECT * FROM artifacts ORDER BY created_at, id")
            return [_ref_from_row(row) for row in rows]

        return iter(self._executor.run_tx(_tx))

    def get_artifact(self, ref_id: str) -> ArtifactRef | None:
        """Fetch one registered artifact reference by id (``None`` if gone)."""

        def _tx(conn: sqlite3.Connection) -> ArtifactRef | None:
            row = conn.execute(
                "SELECT * FROM artifacts WHERE id = ?", (ref_id,)
            ).fetchone()
            return _ref_from_row(row) if row is not None else None

        return self._executor.run_tx(_tx)

    def is_referenced(self, ref_id: str) -> bool:
        """True when any job, work item, or cache entry points at ``ref_id``.

        Referenced artifacts must never be pruned or swept.
        """

        def _tx(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT EXISTS("
                " SELECT 1 FROM jobs"
                "  WHERE input_artifact_id = ? OR result_artifact_id = ?"
                " UNION ALL"
                " SELECT 1 FROM work_items"
                "  WHERE input_artifact_id = ? OR result_artifact_id = ?"
                " UNION ALL"
                " SELECT 1 FROM cache_entries WHERE artifact_id = ?"
                ") AS found",
                (ref_id, ref_id, ref_id, ref_id, ref_id),
            ).fetchone()
            return bool(row["found"])

        return self._executor.run_tx(_tx)

    def mark_result_published(
        self, ref_id: str, *, now: float | None = None
    ) -> bool:
        """Mark an artifact as backing a published result (sweep protection)."""
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE artifacts SET state = 'published',"
                " published_at = COALESCE(published_at, ?)"
                " WHERE id = ? AND state != 'deleted'",
                (ts, ref_id),
            )
            return cur.rowcount == 1

        return self._executor.run_tx(_tx)

    def artifact_refs_for_sweep(self) -> tuple[ArtifactRef, ...]:
        """Refs that must survive a filesystem sweep (referenced or fresh).

        Pass this to ``artifact_store.sweep(known_refs=...)``: everything else
        on disk is unreferenced (or already pruned) and reclaimable once its
        mtime is past the sweep grace period.
        """

        def _tx(conn: sqlite3.Connection) -> list[ArtifactRef]:
            rows = conn.execute(
                "SELECT * FROM artifacts"
                " WHERE state != 'deleted'"
                "   AND ("
                "     id IN (SELECT input_artifact_id FROM jobs"
                "             WHERE input_artifact_id IS NOT NULL)"
                "  OR id IN (SELECT result_artifact_id FROM jobs"
                "             WHERE result_artifact_id IS NOT NULL)"
                "  OR id IN (SELECT input_artifact_id FROM work_items"
                "             WHERE input_artifact_id IS NOT NULL)"
                "  OR id IN (SELECT result_artifact_id FROM work_items"
                "             WHERE result_artifact_id IS NOT NULL)"
                "  OR id IN (SELECT artifact_id FROM cache_entries"
                "             WHERE artifact_id IS NOT NULL)"
                "   )"
                " ORDER BY created_at, id"
            )
            return [_ref_from_row(row) for row in rows]

        return tuple(self._executor.run_tx(_tx))

    # -- admission ---------------------------------------------------------

    def admit_job(
        self,
        *,
        owner: str,
        work_key: str,
        scope: str | None = None,
        request_key: str | None = None,
        presentation: Mapping | None = None,
        normalized_inputs: Mapping | None = None,
        input_ref: ArtifactRef | ArtifactRefLike | tuple | None = None,
        cache_lookup: Mapping | None = None,
        negative_cache_key: str | None = None,
        now: float | None = None,
        expires_at: float | None = None,
        max_active_per_principal: int | None = None,
        max_queued_work: int | None = None,
        max_subscribers: int | None = None,
    ) -> Admission:
        """Durably admit one client request onto (possibly shared) work.

        One transaction covers the request row, the input artifact reference
        (when supplied), and queue admission — the returned
        :class:`Admission` is the acknowledgement.  A live work item for the
        same ``(scope, work_key)`` is joined instead of duplicated.  Private
        inputs default to an owner scope so one request can never share work
        with (or leak to) another principal.

        Raises:
            InputArtifactMissing: If ``input_ref`` is not registered.  No job
                row is created in that case.
            PrincipalQuotaExceeded: The owner already has
                ``max_active_per_principal`` queued-or-running requests.
            QueueCapacityExceeded: The global unique queued-work bound
                (``max_queued_work``) is reached and this request would
                create *new* work (joining live work is still allowed).
            SubscriberLimitExceeded: The global active request/subscriber
                metadata bound (``max_subscribers``) is reached.  Subscribers
                joining deduplicated work count here too, so deduplication
                is never a quota bypass.

        All quota checks run inside the same admission transaction as the
        row inserts, so concurrent racers cannot both slip past a bound.
        """
        if not owner:
            raise JobStoreError("owner is required")
        if not work_key:
            raise JobStoreError("work_key is required")
        owner_scope = scope if scope is not None else f"owner:{owner}"
        if not owner_scope or len(owner_scope) > 256:
            raise JobStoreError("work scope must be a bounded non-empty string")
        request = request_key if request_key is not None else work_key
        ts = self._now() if now is None else float(now)
        job_expires = (
            ts + self.queue_wait_deadline_s if expires_at is None else float(expires_at)
        )
        artifact = _coerce_ref(input_ref) if input_ref is not None else None
        presentation_json = _dump(presentation)
        inputs_json = _dump(normalized_inputs)
        cache_query = dict(cache_lookup or {})
        private_cache_scope = "owner:" + hashlib.sha256(owner.encode("utf-8")).hexdigest()
        if cache_query and cache_query.get("scope") != private_cache_scope:
            cache_query = {}  # A request cannot override its private owner scope.
        cache_request = (
            normalized_inputs.get("cache_request")
            if isinstance(normalized_inputs, Mapping)
            else None
        )
        negative_scope = (
            cache_request.get("scope")
            if isinstance(cache_request, Mapping)
            and cache_request.get("scope") == private_cache_scope
            else None
        )
        job_id = uuid.uuid4().hex
        work_id = uuid.uuid4().hex

        def _tx(conn: sqlite3.Connection) -> Admission:
            if artifact is not None:
                row = conn.execute(
                    "SELECT state FROM artifacts WHERE id = ?", (artifact.id,)
                ).fetchone()
                if row is None or row["state"] == "deleted":
                    raise InputArtifactMissing(
                        f"input artifact {artifact.id} is not registered"
                    )
            # A durable cache candidate wins over queue admission. Its result
            # artifact is still verified by the caller before this job is
            # acknowledged; this transaction only reserves an owner-visible
            # subscriber row and pins the artifact against pruning.
            cache_entry: CacheEntryRecord | None = None
            cache_key_value = cache_query.get("output_key")
            cache_scope_value = cache_query.get("scope")
            if (
                isinstance(cache_scope_value, str)
                and cache_key_value
                and all(
                    isinstance(cache_query.get(name), str) and cache_query[name]
                    for name in (
                        "schema_fingerprint",
                        "config_fingerprint",
                        "model_fingerprint",
                    )
                )
            ):
                cached = conn.execute(
                    "SELECT * FROM cache_entries WHERE scope = ? AND output_key = ?",
                    (cache_scope_value, str(cache_key_value)),
                ).fetchone()
                if (
                    cached is not None
                    and cached["state"] == "verified"
                    and cached["expires_at"] is not None
                    and float(cached["expires_at"]) > ts
                    and cached["artifact_id"] is not None
                    and cached["schema_fingerprint"] == cache_query["schema_fingerprint"]
                    and cached["config_fingerprint"] == cache_query["config_fingerprint"]
                    and cached["model_fingerprint"] == cache_query["model_fingerprint"]
                ):
                    cached_artifact = conn.execute(
                        "SELECT * FROM artifacts WHERE id = ? AND state != 'deleted'",
                        (cached["artifact_id"],),
                    ).fetchone()
                    expected_sha = cache_query.get("source_sha256")
                    try:
                        cached_identity = json.loads(cached["source_identity"])
                    except (TypeError, ValueError):
                        cached_identity = {}
                    if not isinstance(cached_identity, dict):
                        cached_identity = {}
                    actual_sha = cached_identity.get("content_sha256")
                    if isinstance(cached_identity.get("source_identity"), dict):
                        actual_sha = cached_identity["source_identity"].get(
                            "content_sha256", actual_sha
                        )
                    if (
                        cached_artifact is not None
                        and cached_artifact["sha256"] == cached["checksum"]
                        and int(cached_artifact["size_bytes"]) == int(cached["size_bytes"])
                        and (expected_sha is None or actual_sha == expected_sha)
                    ):
                        conn.execute(
                            "UPDATE cache_entries SET accessed_at = ? WHERE id = ?",
                            (ts, cached["id"]),
                        )
                        cache_entry = replace(_cache_from_row(cached), accessed_at=ts)
                        cache_presentation = dict(presentation or {})
                        cache_presentation.update(
                            {
                                "_cache_hit": True,
                                "_cache_entry_id": int(cached["id"]),
                                "_cache_scope": cache_scope_value,
                                "_cache_output_key": str(cache_key_value),
                            }
                        )
                        conn.execute(
                            "INSERT INTO jobs"
                            " (id, owner, work_id, presentation, status, internal_state,"
                            "  terminal_reason, result_artifact_id, created_at, updated_at,"
                            "  finished_at, expires_at)"
                            " VALUES (?, ?, NULL, ?, 'completed', 'completed',"
                            "  'completed', ?, ?, ?, ?, ?)",
                            (
                                job_id,
                                owner,
                                _dump(cache_presentation),
                                cached["artifact_id"],
                                ts,
                                ts,
                                ts,
                                job_expires,
                            ),
                        )
                        return Admission(
                            job_id=job_id,
                            work_id=None,
                            work_created=False,
                            status="completed",
                            internal_state="completed",
                            cache_hit=True,
                            cache_entry=cache_entry,
                        )

            work_created = True
            joined = conn.execute(
                "SELECT id, started_at FROM work_items"
                " WHERE scope = ? AND work_key = ?"
                "   AND state IN ('queued', 'claimed', 'running', 'publishing')",
                (owner_scope, work_key),
            ).fetchone()
            if joined is not None:
                work_id_value = joined["id"]
                work_created = False
                work_started_at = joined["started_at"]
            else:
                work_id_value = work_id
                work_started_at = None
                if negative_cache_key and negative_scope:
                    if len(negative_cache_key) > 256:
                        raise JobStoreError("negative cache key exceeds its bound")
                    negative = conn.execute(
                        "SELECT source_identity, expires_at FROM cache_entries"
                        " WHERE scope = ? AND output_key = ? AND state = 'untrusted'",
                        (negative_scope, _NEGATIVE_CACHE_PREFIX + negative_cache_key),
                    ).fetchone()
                    if negative is not None and negative["expires_at"] is not None:
                        retry_after = float(negative["expires_at"]) - ts
                        if retry_after > 0:
                            try:
                                metadata = json.loads(negative["source_identity"])
                            except (TypeError, ValueError):
                                metadata = {}
                            if metadata.get("kind") == "transient_download_failure":
                                raise DownloadBackoffError(retry_after)
            # Atomic admission quotas (roadmap §4.3): per-principal active
            # requests, global unique queued work (new work only), and global
            # active subscriber/request metadata.  Joining live work still
            # consumes per-principal and subscriber capacity.
            if max_active_per_principal is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM jobs WHERE owner = ?"
                    " AND internal_state IN ('admitted', 'queued', 'running')",
                    (owner,),
                ).fetchone()
                if int(row["n"]) >= int(max_active_per_principal):
                    raise PrincipalQuotaExceeded(
                        "principal already has the configured number of "
                        "active queued-or-running requests"
                    )
            if max_subscribers is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM jobs"
                    " WHERE internal_state IN ('admitted', 'queued', 'running')",
                ).fetchone()
                if int(row["n"]) >= int(max_subscribers):
                    raise SubscriberLimitExceeded(
                        "global active request/subscriber limit reached"
                    )
            if work_created and max_queued_work is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM work_items WHERE state = 'queued'"
                ).fetchone()
                if int(row["n"]) >= int(max_queued_work):
                    raise QueueCapacityExceeded(
                        "global unique queued-work limit reached"
                    )
            if work_created:
                try:
                    conn.execute(
                        "INSERT INTO work_items"
                        " (id, scope, work_key, request_key, phase, state, attempts,"
                        "  max_attempts, fencing_generation, normalized_inputs,"
                        "  input_artifact_id, created_at, updated_at)"
                        " VALUES (?, ?, ?, ?, 'pending', 'queued', 0, ?, 0, ?, ?, ?, ?)",
                        (
                            work_id_value,
                            owner_scope,
                            work_key,
                            request,
                            self.max_attempts,
                            inputs_json,
                            artifact.id if artifact is not None else None,
                            ts,
                            ts,
                        ),
                    )
                except sqlite3.IntegrityError:
                    # A concurrent admission won the live (scope, work_key)
                    # uniqueness race inside our transaction window; join it.
                    joined = conn.execute(
                        "SELECT id, started_at FROM work_items"
                        " WHERE scope = ? AND work_key = ?"
                        "   AND state IN ('queued', 'claimed', 'running', 'publishing')",
                        (owner_scope, work_key),
                    ).fetchone()
                    if joined is None:
                        raise
                    work_id_value = joined["id"]
                    work_created = False
                    work_started_at = joined["started_at"]
            conn.execute(
                "INSERT INTO jobs"
                " (id, owner, work_id, presentation, status, internal_state,"
                "  input_artifact_id, created_at, updated_at, expires_at)"
                " VALUES (?, ?, ?, ?, 'pending', 'admitted', ?, ?, ?, ?)",
                (
                    job_id,
                    owner,
                    work_id_value,
                    presentation_json,
                    artifact.id if artifact is not None else None,
                    ts,
                    ts,
                    job_expires,
                ),
            )
            # A request joining already-started work inherits that start so
            # the processing deadline bounds it like its siblings.
            if work_started_at is not None:
                conn.execute(
                    "UPDATE jobs SET started_at = ?, expires_at = ?"
                    " WHERE id = ? AND started_at IS NULL",
                    (
                        work_started_at,
                        work_started_at + self.processing_deadline_s,
                        job_id,
                    ),
                )
            return Admission(
                job_id=job_id,
                work_id=work_id_value,
                work_created=work_created,
                status="pending",
                internal_state="admitted",
            )

        return self._executor.run_tx(_tx)

    def attach_input_artifact(
        self,
        work_id: str,
        ref: ArtifactRef | ArtifactRefLike | tuple,
        *,
        fencing_generation: int | None = None,
        now: float | None = None,
    ) -> bool:
        """Attach a registered input artifact to a work item (e.g. post-download)."""
        artifact = _coerce_ref(ref)
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT fencing_generation FROM work_items WHERE id = ?", (work_id,)
            ).fetchone()
            if row is None:
                return False
            if (
                fencing_generation is not None
                and row["fencing_generation"] != fencing_generation
            ):
                raise StaleFencingError(
                    f"work {work_id}: fencing generation "
                    f"{fencing_generation} is stale"
                )
            exists = conn.execute(
                "SELECT state FROM artifacts WHERE id = ?", (artifact.id,)
            ).fetchone()
            if exists is None or exists["state"] == "deleted":
                raise InputArtifactMissing(
                    f"input artifact {artifact.id} is not registered"
                )
            conn.execute(
                "UPDATE work_items SET input_artifact_id = ?, updated_at = ?"
                " WHERE id = ?",
                (artifact.id, ts, work_id),
            )
            conn.execute(
                "UPDATE jobs SET input_artifact_id = ?, updated_at = ?"
                " WHERE work_id = ? AND input_artifact_id IS NULL",
                (artifact.id, ts, work_id),
            )
            return True

        return self._executor.run_tx(_tx)

    # -- reads (owner-checked) --------------------------------------------

    def get_job(self, job_id: str, owner: str) -> JobRecord | None:
        """Fetch a job **for its owner**; ``None`` for missing/mismatched.

        A mismatched owner is indistinguishable from a missing job so one
        request cannot probe for another user's requests.
        """

        def _tx(conn: sqlite3.Connection) -> JobRecord | None:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND owner = ?", (job_id, owner)
            ).fetchone()
            return _job_from_row(row) if row is not None else None

        return self._executor.run_tx(_tx)

    def get_job_any(self, job_id: str) -> JobRecord | None:
        """Owner-unchecked fetch for admin/reconciliation tooling only."""

        def _tx(conn: sqlite3.Connection) -> JobRecord | None:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return _job_from_row(row) if row is not None else None

        return self._executor.run_tx(_tx)

    def list_jobs(
        self,
        owner: str,
        *,
        status: str | None = None,
        internal_state: str | None = None,
        limit: int = 50,
    ) -> tuple[JobRecord, ...]:
        """List one owner's jobs (bounded)."""

        def _tx(conn: sqlite3.Connection) -> list[JobRecord]:
            rows = conn.execute(
                "SELECT * FROM jobs"
                " WHERE owner = ?"
                "   AND (? IS NULL OR status = ?)"
                "   AND (? IS NULL OR internal_state = ?)"
                " ORDER BY created_at DESC, id LIMIT ?",
                (owner, status, status, internal_state, internal_state,
                 max(1, min(int(limit), 1000))),
            )
            return [_job_from_row(row) for row in rows]

        return tuple(self._executor.run_tx(_tx))

    def list_jobs_any(
        self,
        *,
        owner: str | None = None,
        status: str | None = None,
        internal_state: str | None = None,
        limit: int = 50,
    ) -> tuple[JobRecord, ...]:
        """Admin listing across owners (bounded)."""

        def _tx(conn: sqlite3.Connection) -> list[JobRecord]:
            rows = conn.execute(
                "SELECT * FROM jobs"
                " WHERE (? IS NULL OR owner = ?)"
                "   AND (? IS NULL OR status = ?)"
                "   AND (? IS NULL OR internal_state = ?)"
                " ORDER BY created_at DESC, id LIMIT ?",
                (owner, owner, status, status, internal_state, internal_state,
                 max(1, min(int(limit), 1000))),
            )
            return [_job_from_row(row) for row in rows]

        return tuple(self._executor.run_tx(_tx))

    def get_work(self, work_id: str) -> WorkRecord | None:
        """Fetch a work item by id (operational view)."""

        def _tx(conn: sqlite3.Connection) -> WorkRecord | None:
            row = conn.execute(
                "SELECT * FROM work_items WHERE id = ?", (work_id,)
            ).fetchone()
            return _work_from_row(row) if row is not None else None

        return self._executor.run_tx(_tx)

    def get_live_work(self, scope: str, work_key: str) -> WorkRecord | None:
        """Fetch the live work item for ``(scope, work_key)``, if any."""

        def _tx(conn: sqlite3.Connection) -> WorkRecord | None:
            row = conn.execute(
                "SELECT * FROM work_items"
                " WHERE scope = ? AND work_key = ?"
                "   AND state IN ('queued', 'claimed', 'running', 'publishing')",
                (scope, work_key),
            ).fetchone()
            return _work_from_row(row) if row is not None else None

        return self._executor.run_tx(_tx)

    # -- worker lock -------------------------------------------------------

    def acquire_worker_lock(
        self,
        worker: str,
        *,
        now: float | None = None,
        ttl_s: float | None = None,
    ) -> WorkerLock | None:
        """Acquire/renew the single-host worker ownership lock.

        Returns the lock on success and ``None`` when a *different* worker
        holds a live lock — launching a second worker must not load a second
        model set.  An expired lock can be taken over (fencing generation is
        bumped so the previous holder cannot publish afterwards).
        """
        ts = self._now() if now is None else float(now)
        ttl = self.worker_lock_ttl_s if ttl_s is None else float(ttl_s)

        def _tx(conn: sqlite3.Connection) -> WorkerLock | None:
            row = conn.execute(
                "SELECT * FROM worker_locks WHERE name = ?", (WORKER_LOCK_NAME,)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO worker_locks"
                    " (name, owner, fencing_generation, acquired_at, heartbeat_at,"
                    "  expires_at)"
                    " VALUES (?, ?, 1, ?, ?, ?)",
                    (WORKER_LOCK_NAME, worker, ts, ts, ts + ttl),
                )
            elif row["owner"] == worker:
                conn.execute(
                    "UPDATE worker_locks SET heartbeat_at = ?, expires_at = ?"
                    " WHERE name = ? AND owner = ?",
                    (ts, ts + ttl, WORKER_LOCK_NAME, worker),
                )
            elif row["expires_at"] > ts:
                return None  # a second live worker must not claim
            else:
                conn.execute(
                    "UPDATE worker_locks SET owner = ?,"
                    " fencing_generation = fencing_generation + 1,"
                    " acquired_at = ?, heartbeat_at = ?, expires_at = ?"
                    " WHERE name = ?",
                    (worker, ts, ts, ts + ttl, WORKER_LOCK_NAME),
                )
            fresh = conn.execute(
                "SELECT * FROM worker_locks WHERE name = ?", (WORKER_LOCK_NAME,)
            ).fetchone()
            return WorkerLock(
                name=fresh["name"],
                owner=fresh["owner"],
                fencing_generation=fresh["fencing_generation"],
                acquired_at=fresh["acquired_at"],
                heartbeat_at=fresh["heartbeat_at"],
                expires_at=fresh["expires_at"],
            )

        return self._executor.run_tx(_tx)

    def heartbeat_worker_lock(
        self,
        worker: str,
        *,
        now: float | None = None,
        ttl_s: float | None = None,
    ) -> bool:
        """Extend the worker lock; ``False`` when not the lock owner."""
        ts = self._now() if now is None else float(now)
        ttl = self.worker_lock_ttl_s if ttl_s is None else float(ttl_s)

        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE worker_locks SET heartbeat_at = ?, expires_at = ?"
                " WHERE name = ? AND owner = ?",
                (ts, ts + ttl, WORKER_LOCK_NAME, worker),
            )
            return cur.rowcount == 1

        return self._executor.run_tx(_tx)

    def release_worker_lock(self, worker: str) -> bool:
        """Release the worker lock if ``worker`` owns it."""

        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "DELETE FROM worker_locks WHERE name = ? AND owner = ?",
                (WORKER_LOCK_NAME, worker),
            )
            return cur.rowcount == 1

        return self._executor.run_tx(_tx)

    def worker_lock_status(self) -> WorkerLock | None:
        """Current worker lock row (live or expired), if any."""

        def _tx(conn: sqlite3.Connection) -> WorkerLock | None:
            row = conn.execute(
                "SELECT * FROM worker_locks WHERE name = ?", (WORKER_LOCK_NAME,)
            ).fetchone()
            if row is None:
                return None
            return WorkerLock(
                name=row["name"],
                owner=row["owner"],
                fencing_generation=row["fencing_generation"],
                acquired_at=row["acquired_at"],
                heartbeat_at=row["heartbeat_at"],
                expires_at=row["expires_at"],
            )

        return self._executor.run_tx(_tx)

    # -- claims, leases, fencing ------------------------------------------

    def claim_next(
        self,
        *,
        worker: str,
        now: float | None = None,
        lease_ttl_s: float | None = None,
        scope: str | None = None,
    ) -> ClaimedWork | None:
        """Claim the next queued work item for ``worker`` (fair round-robin).

        Requires the single-host worker lock (:class:`WorkerLockError`).
        Claims are transactional: exactly one claimer wins a given work item
        even under concurrency.  The claim increments ``attempts`` (bounded
        retry: at most ``max_attempts`` execution attempts per work item) and
        bumps the fencing generation, so any previous attempt's publication
        is stale from this moment on.

        Scheduling order (roadmap §4.3): **round-robin across principals
        (scopes) with FIFO within each principal**.  Scopes with claimable
        work rotate in a stable circular order seeded from the oldest queued
        head; the rotation cursor (``schedule_state.claim_cursor``, the scope
        served most recently) is persisted transactionally with the claim, so
        fair ordering survives restarts and worker handover.  A global FIFO
        full of one principal's jobs therefore cannot starve the others, and
        within one scope the oldest job still runs first.
        """
        ts = self._now() if now is None else float(now)
        ttl = self.lease_ttl_s if lease_ttl_s is None else float(lease_ttl_s)

        def _tx(conn: sqlite3.Connection) -> ClaimedWork | None:
            self._require_worker_lock(conn, worker, ts)
            rows = conn.execute(
                "SELECT * FROM work_items AS w"
                " WHERE w.state = 'queued' AND w.attempts < w.max_attempts"
                "   AND (? IS NULL OR w.scope = ?)"
                " ORDER BY w.scope, w.created_at, w.id",
                (scope, scope),
            ).fetchall()
            if not rows:
                return None
            heads: dict[str, sqlite3.Row] = {}
            for row in rows:
                heads.setdefault(row["scope"], row)
            cursor_row = conn.execute(
                "SELECT value FROM schedule_state WHERE name = 'claim_cursor'"
            ).fetchone()
            cursor = cursor_row["value"] if cursor_row is not None else None
            ordered_scopes = sorted(heads)
            if cursor is None:
                # First claim ever: start rotation at the oldest waiting head.
                chosen_scope = min(
                    ordered_scopes,
                    key=lambda s: (heads[s]["created_at"], heads[s]["id"]),
                )
            else:
                chosen_scope = next(
                    (s for s in ordered_scopes if s > cursor), ordered_scopes[0]
                )
            row = heads[chosen_scope]
            cur = conn.execute(
                "UPDATE work_items SET state = 'claimed', attempts = attempts + 1,"
                " lease_owner = ?, lease_expires_at = ?,"
                " fencing_generation = fencing_generation + 1,"
                " started_at = COALESCE(started_at, ?), updated_at = ?"
                " WHERE id = ? AND state = 'queued'",
                (worker, ts + ttl, ts, ts, row["id"]),
            )
            if cur.rowcount != 1:
                return None  # lost the race; caller may retry
            conn.execute(
                "INSERT INTO schedule_state (name, value, updated_at)"
                " VALUES ('claim_cursor', ?, ?)"
                " ON CONFLICT(name) DO UPDATE SET"
                "  value = excluded.value, updated_at = excluded.updated_at",
                (chosen_scope, ts),
            )
            conn.execute(
                "UPDATE jobs SET internal_state = 'running',"
                " started_at = COALESCE(started_at, ?),"
                " expires_at = ?, updated_at = ?"
                " WHERE work_id = ? AND internal_state IN ('admitted', 'queued')",
                (ts, ts + self.processing_deadline_s, ts, row["id"]),
            )
            claimed = conn.execute(
                "SELECT * FROM work_items WHERE id = ?", (row["id"],)
            ).fetchone()
            work = _work_from_row(claimed)
            return ClaimedWork(work=work, fencing_generation=work.fencing_generation)

        return self._executor.run_tx(_tx)

    def heartbeat(
        self,
        work_id: str,
        worker: str,
        fencing_generation: int,
        *,
        now: float | None = None,
        lease_ttl_s: float | None = None,
    ) -> bool:
        """Renew the execution lease (supervisor heartbeat).

        ``False`` when the caller no longer owns the work (lost lease or a
        takeover bumped the fencing generation) — the caller must stop.
        """
        ts = self._now() if now is None else float(now)
        ttl = self.lease_ttl_s if lease_ttl_s is None else float(lease_ttl_s)

        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE work_items SET lease_expires_at = ?, updated_at = ?"
                " WHERE id = ? AND lease_owner = ? AND fencing_generation = ?"
                "   AND state IN ('claimed', 'running', 'publishing')",
                (ts + ttl, ts, work_id, worker, fencing_generation),
            )
            return cur.rowcount == 1

        return self._executor.run_tx(_tx)

    def set_phase(
        self,
        work_id: str,
        fencing_generation: int,
        phase: str,
        *,
        now: float | None = None,
    ) -> None:
        """Record the current processing phase (mirrored to public status)."""
        if phase not in PHASES:
            raise JobStoreError(f"unknown phase {phase!r} (expected one of {PHASES})")
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> None:
            row = conn.execute(
                "SELECT state, fencing_generation FROM work_items WHERE id = ?",
                (work_id,),
            ).fetchone()
            if row is None:
                raise JobStoreError(f"unknown work item {work_id}")
            if row["fencing_generation"] != fencing_generation:
                raise StaleFencingError(
                    f"work {work_id}: fencing generation {fencing_generation} is stale"
                )
            if row["state"] not in ("claimed", "running", "publishing"):
                raise JobStoreError(
                    f"work {work_id} is {row['state']}; cannot set phase"
                )
            if row["state"] == "claimed":
                conn.execute(
                    "UPDATE work_items SET phase = ?, state = 'running', updated_at = ?"
                    " WHERE id = ?",
                    (phase, ts, work_id),
                )
            else:
                conn.execute(
                    "UPDATE work_items SET phase = ?, updated_at = ? WHERE id = ?",
                    (phase, ts, work_id),
                )
            conn.execute(
                "UPDATE jobs SET status = ?, updated_at = ?"
                " WHERE work_id = ? AND internal_state IN ('admitted', 'queued', 'running')",
                (_PUBLIC_STATUS_BY_PHASE[phase], ts, work_id),
            )

        self._executor.run_tx(_tx)

    def begin_publish(
        self,
        work_id: str,
        fencing_generation: int,
        *,
        result_artifact: ArtifactRef | ArtifactRefLike | tuple | None = None,
        now: float | None = None,
    ) -> None:
        """Move claimed/running work into ``publishing``.

        Pass the already-registered ``result_artifact`` (registered after the
        artifact module's durable ``put_stream``): linking it here is what
        makes a crash before :meth:`complete_work` resolvable — startup
        reconciliation finalises the publication when the linked result is
        durable and verifiable, and never publishes an unverifiable one.
        """
        ts = self._now() if now is None else float(now)
        artifact = _coerce_ref(result_artifact) if result_artifact is not None else None

        def _tx(conn: sqlite3.Connection) -> None:
            if artifact is not None:
                exists = conn.execute(
                    "SELECT state FROM artifacts WHERE id = ?", (artifact.id,)
                ).fetchone()
                if exists is None or exists["state"] == "deleted":
                    raise ArtifactNotRegistered(
                        f"result artifact {artifact.id} is not registered"
                    )
            cur = conn.execute(
                "UPDATE work_items SET state = 'publishing', phase = 'publishing',"
                " result_artifact_id = COALESCE(?, result_artifact_id),"
                " updated_at = ?"
                " WHERE id = ? AND fencing_generation = ?"
                "   AND state IN ('claimed', 'running', 'publishing')",
                (
                    artifact.id if artifact is not None else None,
                    ts,
                    work_id,
                    fencing_generation,
                ),
            )
            if cur.rowcount != 1:
                row = conn.execute(
                    "SELECT fencing_generation, state FROM work_items WHERE id = ?",
                    (work_id,),
                ).fetchone()
                if row is not None and row["fencing_generation"] != fencing_generation:
                    raise StaleFencingError(
                        f"work {work_id}: fencing generation "
                        f"{fencing_generation} is stale"
                    )
                raise JobStoreError(f"work {work_id} cannot enter publishing")
            conn.execute(
                "UPDATE jobs SET status = 'formatting', updated_at = ?"
                " WHERE work_id = ?"
                "   AND internal_state IN ('admitted', 'queued', 'running')",
                (ts, work_id),
            )

        self._executor.run_tx(_tx)

    def complete_work(
        self,
        work_id: str,
        fencing_generation: int,
        *,
        result_artifact: ArtifactRef | ArtifactRefLike | tuple | None = None,
        result_ref: str | None = None,
        cache_entry: Mapping[str, Any] | None = None,
        cache_hit: Mapping[str, Any] | None = None,
        now: float | None = None,
    ) -> bool:
        """Publish a result terminal state (idempotent completion).

        Accepts a replay of the *same* completed publication (same result) —
        at-least-once execution retries must be able to confirm completion.
        A stale fencing generation raises :class:`StaleFencingError`: a
        replaced/aborted attempt can never publish its result.
        """
        ts = self._now() if now is None else float(now)
        artifact = _coerce_ref(result_artifact) if result_artifact is not None else None
        cache_hit_info = None
        if isinstance(cache_hit, Mapping):
            scope_value = cache_hit.get("scope")
            key_value = cache_hit.get("output_key")
            entry_id_value = cache_hit.get("entry_id")
            if (
                isinstance(scope_value, str)
                and 0 < len(scope_value) <= 256
                and isinstance(key_value, str)
                and 0 < len(key_value) <= 512
                and (entry_id_value is None or (isinstance(entry_id_value, int) and entry_id_value > 0))
            ):
                cache_hit_info = {
                    "scope": scope_value,
                    "output_key": key_value,
                    "entry_id": entry_id_value,
                }

        def _mark_cache_hit(conn: sqlite3.Connection) -> None:
            if cache_hit_info is None:
                return
            entry_id = cache_hit_info["entry_id"]
            if entry_id is None:
                cache_row = conn.execute(
                    "SELECT id FROM cache_entries WHERE scope = ? AND output_key = ?"
                    " AND state = 'verified'",
                    (cache_hit_info["scope"], cache_hit_info["output_key"]),
                ).fetchone()
                entry_id = int(cache_row["id"]) if cache_row is not None else None
            jobs = conn.execute(
                "SELECT id, presentation FROM jobs WHERE work_id = ?", (work_id,)
            ).fetchall()
            for job in jobs:
                try:
                    presentation = json.loads(job["presentation"] or "{}")
                except (TypeError, ValueError):
                    presentation = {}
                if not isinstance(presentation, dict):
                    presentation = {}
                presentation.update(
                    {
                        "_cache_hit": True,
                        "_cache_scope": cache_hit_info["scope"],
                        "_cache_output_key": cache_hit_info["output_key"],
                        "_cache_entry_id": entry_id,
                    }
                )
                conn.execute(
                    "UPDATE jobs SET presentation = ? WHERE id = ?",
                    (_dump(presentation), job["id"]),
                )

        def _tx(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT * FROM work_items WHERE id = ?", (work_id,)
            ).fetchone()
            if row is None:
                raise JobStoreError(f"unknown work item {work_id}")
            if row["state"] == "done":
                stored = row["result_artifact_id"]
                wanted = artifact.id if artifact is not None else None
                if wanted is not None and stored is not None and stored != wanted:
                    raise StaleFencingError(
                        f"work {work_id} already completed with a different result"
                    )
                if cache_entry is not None and stored is not None:
                    # A bad optional cache envelope must not invalidate an
                    # already successful result publication.
                    with contextlib.suppress(
                        JobStoreError, TypeError, ValueError, OverflowError
                    ):
                        self._put_cache_entry_conn(
                            conn, metadata=cache_entry, artifact_id=stored, now=ts
                        )
                _mark_cache_hit(conn)
                return True  # idempotent replay
            if row["fencing_generation"] != fencing_generation:
                raise StaleFencingError(
                    f"work {work_id}: fencing generation {fencing_generation} is stale"
                )
            if row["state"] not in ("claimed", "running", "publishing"):
                raise JobStoreError(
                    f"work {work_id} is {row['state']}; cannot complete"
                )
            if artifact is not None:
                exists = conn.execute(
                    "SELECT state FROM artifacts WHERE id = ?", (artifact.id,)
                ).fetchone()
                if exists is None or exists["state"] == "deleted":
                    raise ArtifactNotRegistered(
                        f"result artifact {artifact.id} is not registered"
                    )
            conn.execute(
                "UPDATE work_items SET state = 'done', phase = 'publishing',"
                " result_artifact_id = COALESCE(?, result_artifact_id),"
                " result_ref = COALESCE(?, result_ref),"
                " error = NULL, terminal_reason = 'completed',"
                " finished_at = ?, updated_at = ?,"
                " lease_owner = NULL, lease_expires_at = NULL"
                " WHERE id = ?",
                (
                    artifact.id if artifact is not None else None,
                    result_ref,
                    ts,
                    ts,
                    work_id,
                ),
            )
            conn.execute(
                "UPDATE jobs SET status = 'completed', internal_state = 'completed',"
                " terminal_reason = 'completed',"
                " result_artifact_id = COALESCE(?, result_artifact_id),"
                " finished_at = ?, updated_at = ?"
                " WHERE work_id = ?"
                "   AND internal_state IN ('admitted', 'queued', 'running')",
                (artifact.id if artifact is not None else None, ts, ts, work_id),
            )
            published_artifact_id = (
                artifact.id if artifact is not None else row["result_artifact_id"]
            )
            if artifact is not None:
                conn.execute(
                    "UPDATE artifacts SET state = 'published',"
                    " published_at = COALESCE(published_at, ?)"
                    " WHERE id = ? AND state != 'deleted'",
                    (ts, artifact.id),
                )
            if cache_entry is not None and published_artifact_id is not None:
                # Cache publication is optional; it never turns a good
                # artifact/result into a failed work item.
                with contextlib.suppress(
                    JobStoreError, TypeError, ValueError, OverflowError
                ):
                    self._put_cache_entry_conn(
                        conn,
                        metadata=cache_entry,
                        artifact_id=published_artifact_id,
                        now=ts,
                    )
            _mark_cache_hit(conn)
            return True

        return self._executor.run_tx(_tx)

    def fail_work(
        self,
        work_id: str,
        fencing_generation: int,
        *,
        error: object,
        terminal_reason: str = "work_failed",
        retryable: bool = False,
        now: float | None = None,
    ) -> str:
        """Fail (or requeue, when retryable and within attempts) a work item.

        Returns the resulting work state: ``'queued'`` for a bounded retry or
        ``'failed'`` for the terminal outcome.  A retry bumps the fencing
        generation so the failed attempt cannot publish later.
        """
        ts = self._now() if now is None else float(now)
        message = safe_error(error)

        def _tx(conn: sqlite3.Connection) -> str:
            row = conn.execute(
                "SELECT * FROM work_items WHERE id = ?", (work_id,)
            ).fetchone()
            if row is None:
                raise JobStoreError(f"unknown work item {work_id}")
            if row["fencing_generation"] != fencing_generation:
                raise StaleFencingError(
                    f"work {work_id}: fencing generation {fencing_generation} is stale"
                )
            if row["state"] not in ("claimed", "running", "publishing", "queued"):
                raise JobStoreError(
                    f"work {work_id} is {row['state']}; cannot fail"
                )
            if (
                terminal_reason == "download_failed"
                and not (retryable and row["attempts"] < row["max_attempts"])
            ):
                request_inputs = _loads_dict(row["normalized_inputs"])
                cache_request = request_inputs.get("cache_request")
                if isinstance(cache_request, dict):
                    negative_scope = cache_request.get("scope")
                    negative_key = cache_request.get("negative_cache_key")
                    if isinstance(negative_scope, str) and isinstance(negative_key, str) and negative_key:
                        ttl = DEFAULT_NEGATIVE_CACHE_TTL_S
                        metadata = _dump(
                            {
                                "kind": "transient_download_failure",
                                "reason": safe_error(error),
                            }
                        )
                        conn.execute(
                            "INSERT INTO cache_entries"
                            " (scope, output_key, schema_fingerprint, config_fingerprint,"
                            "  model_fingerprint, source_identity, artifact_id, checksum,"
                            "  size_bytes, state, created_at, accessed_at, expires_at)"
                            " VALUES (?, ?, 'negative', 'negative', 'negative', ?, NULL, '',"
                            "  0, 'untrusted', ?, ?, ?)"
                            " ON CONFLICT(scope, output_key) DO UPDATE SET"
                            "  schema_fingerprint = 'negative', config_fingerprint = 'negative',"
                            "  model_fingerprint = 'negative', source_identity = excluded.source_identity,"
                            "  artifact_id = NULL, checksum = '', size_bytes = 0, state = 'untrusted',"
                            "  created_at = excluded.created_at, accessed_at = excluded.accessed_at,"
                            "  expires_at = excluded.expires_at",
                            (
                                negative_scope,
                                _NEGATIVE_CACHE_PREFIX + negative_key,
                                metadata,
                                ts,
                                ts,
                                ts + ttl,
                            ),
                        )
            if retryable and row["attempts"] < row["max_attempts"]:
                conn.execute(
                    "UPDATE work_items SET state = 'queued', phase = 'pending',"
                    " lease_owner = NULL, lease_expires_at = NULL,"
                    " fencing_generation = fencing_generation + 1,"
                    " error = ?, updated_at = ?"
                    " WHERE id = ?",
                    (message, ts, work_id),
                )
                conn.execute(
                    "UPDATE jobs SET status = 'pending', internal_state = 'queued',"
                    " updated_at = ?"
                    " WHERE work_id = ?"
                    "   AND internal_state IN ('admitted', 'queued', 'running')",
                    (ts, work_id),
                )
                return "queued"
            reason = "attempts_exhausted" if retryable else terminal_reason
            conn.execute(
                "UPDATE work_items SET state = 'failed',"
                " lease_owner = NULL, lease_expires_at = NULL,"
                " error = ?, terminal_reason = ?,"
                " finished_at = ?, updated_at = ?"
                " WHERE id = ?",
                (message, reason, ts, ts, work_id),
            )
            conn.execute(
                "UPDATE jobs SET status = 'failed', internal_state = 'failed',"
                " error = ?, terminal_reason = ?,"
                " finished_at = ?, updated_at = ?"
                " WHERE work_id = ?"
                "   AND internal_state IN ('admitted', 'queued', 'running')",
                (message, reason, ts, ts, work_id),
            )
            return "failed"

        return self._executor.run_tx(_tx)

    # -- cancellation and expiry ------------------------------------------

    def cancel_job(
        self,
        job_id: str,
        owner: str,
        *,
        reason: str = "cancelled_by_owner",
        now: float | None = None,
    ) -> bool:
        """Cancel one subscriber request (owner-checked, idempotent).

        Underlying work keeps running while other authorised subscribers
        remain; it is cancelled only when the last active request goes away.
        A cancelled request reports public status ``failed`` with
        ``terminal_reason='cancelled_by_owner'`` (additive contract).
        """
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND owner = ?", (job_id, owner)
            ).fetchone()
            if row is None:
                return False
            if row["internal_state"] in TERMINAL_JOB_STATES:
                return False
            conn.execute(
                "UPDATE jobs SET status = 'failed', internal_state = 'cancelled',"
                " terminal_reason = ?, cancelled_at = ?, finished_at = ?,"
                " updated_at = ?"
                " WHERE id = ?",
                (reason, ts, ts, ts, job_id),
            )
            if row["work_id"] is not None:
                remaining = conn.execute(
                    "SELECT COUNT(*) AS n FROM jobs"
                    " WHERE work_id = ?"
                    "   AND internal_state IN ('admitted', 'queued', 'running')",
                    (row["work_id"],),
                ).fetchone()
                if int(remaining["n"]) == 0:
                    conn.execute(
                        "UPDATE work_items SET state = 'cancelled',"
                        " lease_owner = NULL, lease_expires_at = NULL,"
                        " fencing_generation = fencing_generation + 1,"
                        " terminal_reason = 'no_active_subscribers',"
                        " finished_at = ?, updated_at = ?"
                        " WHERE id = ? AND state IN"
                        " ('queued', 'claimed', 'running', 'publishing')",
                        (ts, ts, row["work_id"]),
                    )
            return True

        return self._executor.run_tx(_tx)

    # -- reconciliation (DB side) -----------------------------------------

    def reconcile(
        self,
        *,
        now: float | None = None,
        verify_artifact: Callable[[ArtifactRef], bool] | None = None,
        dry_run: bool = False,
    ) -> ReconcileReport:
        """Bring database state back to a consistent, bounded reality.

        * interrupted publications are finalised when their result artifact
          is durably registered (and verifiable), otherwise resolved as a
          failed attempt;
        * stale active leases (expired, or owned by a worker that no longer
          holds the worker lock) are reclaimed with bounded attempts —
          requeued within ``max_attempts``, terminally failed otherwise;
        * work overdue past the processing deadline fails explicitly;
        * a missing input artifact becomes an explicit terminal error
          (``terminal_reason='input_missing'``), never a stuck job;
        * queued jobs stay discoverable; jobs past their deadline expire with
          an explicit terminal reason; jobs orphaned by terminal work are
          closed to match;
        * completed outputs are published (artifact rows marked).

        ``verify_artifact`` optionally injects filesystem verification (the
        artifact module's ``verify``); without it the database rows are
        trusted.  ``dry_run`` computes the same report but rolls back.
        """
        ts = self._now() if now is None else float(now)
        verify = verify_artifact or (lambda ref: True)

        def _tx(conn: sqlite3.Connection) -> ReconcileReport:
            report = _ReconcileBuilder()

            # 1. Finalise interrupted publications whose result is durable.
            for row in conn.execute(
                "SELECT * FROM work_items"
                " WHERE state = 'publishing' AND result_artifact_id IS NOT NULL"
            ):
                artifact_row = conn.execute(
                    "SELECT * FROM artifacts WHERE id = ? AND state != 'deleted'",
                    (row["result_artifact_id"],),
                ).fetchone()
                if artifact_row is None:
                    ok = False
                else:
                    ok = verify(_ref_from_row(artifact_row))
                if not ok:
                    # Resolution (requeue/fail) happens in the stale-lease
                    # pass below; record the interrupted publication here.
                    report.failed_publications.append(row["id"])
                if ok:
                    conn.execute(
                        "UPDATE work_items SET state = 'done',"
                        " lease_owner = NULL, lease_expires_at = NULL,"
                        " terminal_reason = 'completed',"
                        " finished_at = COALESCE(finished_at, ?), updated_at = ?"
                        " WHERE id = ?",
                        (ts, ts, row["id"]),
                    )
                    conn.execute(
                        "UPDATE jobs SET status = 'completed',"
                        " internal_state = 'completed',"
                        " terminal_reason = 'completed',"
                        " finished_at = COALESCE(finished_at, ?), updated_at = ?"
                        " WHERE work_id = ?"
                        "   AND internal_state IN ('admitted', 'queued', 'running')",
                        (ts, ts, row["id"]),
                    )
                    conn.execute(
                        "UPDATE artifacts SET state = 'published',"
                        " published_at = COALESCE(published_at, ?)"
                        " WHERE id = ? AND state != 'deleted'",
                        (ts, row["result_artifact_id"]),
                    )
                    report.finalized_publications.append(row["id"])
                    report.published_artifacts.append(row["result_artifact_id"])

            # 2. Processing deadline: live work started too long ago.
            for row in conn.execute(
                "SELECT * FROM work_items"
                " WHERE state IN ('claimed', 'running', 'publishing')"
                "   AND started_at IS NOT NULL"
            ):
                if ts - row["started_at"] <= self.processing_deadline_s:
                    continue
                conn.execute(
                    "UPDATE work_items SET state = 'failed',"
                    " lease_owner = NULL, lease_expires_at = NULL,"
                    " fencing_generation = fencing_generation + 1,"
                    " terminal_reason = 'processing_deadline_exceeded',"
                    " error = ?, finished_at = ?, updated_at = ?"
                    " WHERE id = ?",
                    (
                        safe_error("processing deadline exceeded"),
                        ts,
                        ts,
                        row["id"],
                    ),
                )
                conn.execute(
                    "UPDATE jobs SET status = 'failed', internal_state = 'expired',"
                    " terminal_reason = 'processing_deadline_exceeded',"
                    " error = ?, finished_at = ?, updated_at = ?"
                    " WHERE work_id = ?"
                    "   AND internal_state IN ('admitted', 'queued', 'running')",
                    (
                        safe_error("processing deadline exceeded"),
                        ts,
                        ts,
                        row["id"],
                    ),
                )
                report.failed_processing_deadline.append(row["id"])

            # 3. Reclaim stale leases (expired, or holder lost the worker lock).
            for row in conn.execute(
                "SELECT * FROM work_items"
                " WHERE state IN ('claimed', 'running', 'publishing')"
            ):
                stale = row["lease_expires_at"] is None or row["lease_expires_at"] < ts
                if not stale and row["lease_owner"] is not None:
                    held = conn.execute(
                        "SELECT 1 FROM worker_locks"
                        " WHERE name = ? AND owner = ? AND expires_at > ?",
                        (WORKER_LOCK_NAME, row["lease_owner"], ts),
                    ).fetchone()
                    stale = held is None
                if not stale:
                    continue
                conn.execute(
                    "UPDATE work_items SET fencing_generation = fencing_generation + 1"
                    " WHERE id = ?",
                    (row["id"],),
                )
                if row["attempts"] < row["max_attempts"]:
                    conn.execute(
                        "UPDATE work_items SET state = 'queued', phase = 'pending',"
                        " lease_owner = NULL, lease_expires_at = NULL,"
                        " updated_at = ?"
                        " WHERE id = ?",
                        (ts, row["id"]),
                    )
                    conn.execute(
                        "UPDATE jobs SET status = 'pending',"
                        " internal_state = 'queued', updated_at = ?"
                        " WHERE work_id = ?"
                        "   AND internal_state IN ('admitted', 'queued', 'running')",
                        (ts, row["id"]),
                    )
                    report.requeued.append(row["id"])
                else:
                    message = safe_error("worker lease lost; attempts exhausted")
                    conn.execute(
                        "UPDATE work_items SET state = 'failed',"
                        " lease_owner = NULL, lease_expires_at = NULL,"
                        " error = ?, terminal_reason = 'attempts_exhausted',"
                        " finished_at = ?, updated_at = ?"
                        " WHERE id = ?",
                        (message, ts, ts, row["id"]),
                    )
                    conn.execute(
                        "UPDATE jobs SET status = 'failed',"
                        " internal_state = 'failed',"
                        " error = ?, terminal_reason = 'attempts_exhausted',"
                        " finished_at = ?, updated_at = ?"
                        " WHERE work_id = ?"
                        "   AND internal_state IN ('admitted', 'queued', 'running')",
                        (message, ts, ts, row["id"]),
                    )
                    report.failed_attempts_exhausted.append(row["id"])

            # 4. Missing/corrupt input artifacts are explicit terminal errors.
            for row in conn.execute(
                "SELECT * FROM work_items"
                " WHERE state IN ('queued', 'claimed', 'running', 'publishing')"
                "   AND input_artifact_id IS NOT NULL"
            ):
                artifact_row = conn.execute(
                    "SELECT * FROM artifacts WHERE id = ?", (row["input_artifact_id"],)
                ).fetchone()
                if artifact_row is None or artifact_row["state"] == "deleted":
                    missing = True
                else:
                    missing = not verify(_ref_from_row(artifact_row))
                if not missing:
                    continue
                message = safe_error("input artifact is missing or unreadable")
                conn.execute(
                    "UPDATE work_items SET state = 'failed',"
                    " lease_owner = NULL, lease_expires_at = NULL,"
                    " fencing_generation = fencing_generation + 1,"
                    " error = ?, terminal_reason = 'input_missing',"
                    " finished_at = ?, updated_at = ?"
                    " WHERE id = ?",
                    (message, ts, ts, row["id"]),
                )
                conn.execute(
                    "UPDATE jobs SET status = 'failed', internal_state = 'failed',"
                    " error = ?, terminal_reason = 'input_missing',"
                    " finished_at = ?, updated_at = ?"
                    " WHERE work_id = ?"
                    "   AND internal_state IN ('admitted', 'queued', 'running')",
                    (message, ts, ts, row["id"]),
                )
                report.input_missing.append(row["id"])

            # 5. Job deadlines: queue wait (work not started) and processing.
            for row in conn.execute(
                "SELECT * FROM jobs"
                " WHERE internal_state IN ('admitted', 'queued', 'running')"
                "   AND expires_at IS NOT NULL AND expires_at < ?",
                (ts,),
            ):
                reason = (
                    "processing_deadline_exceeded"
                    if row["started_at"] is not None
                    else "queue_wait_deadline_exceeded"
                )
                message = safe_error("job deadline exceeded")
                conn.execute(
                    "UPDATE jobs SET status = 'failed', internal_state = 'expired',"
                    " terminal_reason = ?, error = ?,"
                    " finished_at = ?, updated_at = ?"
                    " WHERE id = ?",
                    (reason, message, ts, ts, row["id"]),
                )
                report.expired_jobs.append(row["id"])

            # 6. Work with no remaining active request expires; live work
            #    leased/queued but orphaned must not stay stuck.
            for row in conn.execute(
                "SELECT * FROM work_items"
                " WHERE state IN ('queued', 'claimed', 'running', 'publishing')"
            ):
                active = conn.execute(
                    "SELECT COUNT(*) AS n FROM jobs"
                    " WHERE work_id = ?"
                    "   AND internal_state IN ('admitted', 'queued', 'running')",
                    (row["id"],),
                ).fetchone()
                if int(active["n"]) > 0:
                    continue
                conn.execute(
                    "UPDATE work_items SET state = 'expired',"
                    " lease_owner = NULL, lease_expires_at = NULL,"
                    " fencing_generation = fencing_generation + 1,"
                    " terminal_reason = 'no_active_subscribers',"
                    " finished_at = ?, updated_at = ?"
                    " WHERE id = ?",
                    (ts, ts, row["id"]),
                )
                report.expired_work.append(row["id"])

            # 7. Close jobs orphaned by terminal work (crash mid-propagation).
            for row in conn.execute(
                "SELECT jobs.id AS job_id, work_items.state AS work_state,"
                "       work_items.terminal_reason AS work_reason"
                " FROM jobs JOIN work_items ON jobs.work_id = work_items.id"
                " WHERE jobs.internal_state IN ('admitted', 'queued', 'running')"
                "   AND work_items.state IN ('done', 'failed', 'cancelled', 'expired')"
            ):
                if row["work_state"] == "done":
                    status, internal, reason = "completed", "completed", "completed"
                elif row["work_state"] == "failed":
                    status, internal = "failed", "failed"
                    reason = row["work_reason"] or "work_failed"
                elif row["work_state"] == "cancelled":
                    status, internal, reason = "failed", "cancelled", "work_cancelled"
                else:
                    status, internal, reason = "failed", "expired", "work_expired"
                conn.execute(
                    "UPDATE jobs SET status = ?, internal_state = ?,"
                    " terminal_reason = ?, finished_at = ?, updated_at = ?"
                    " WHERE id = ?",
                    (status, internal, reason, ts, ts, row["job_id"]),
                )
                report.closed_orphan_jobs.append(row["job_id"])

            # 8. Completed outputs published: keep artifact state truthful.
            for row in conn.execute(
                "SELECT result_artifact_id FROM work_items"
                " WHERE state = 'done' AND result_artifact_id IS NOT NULL"
            ):
                cur = conn.execute(
                    "UPDATE artifacts SET state = 'published',"
                    " published_at = COALESCE(published_at, ?)"
                    " WHERE id = ? AND state = 'registered'",
                    (ts, row["result_artifact_id"]),
                )
                if cur.rowcount:
                    report.published_artifacts.append(row["result_artifact_id"])

            return report.build()

        return self._executor.run_tx(_tx, commit=not dry_run)

    # -- pruning -----------------------------------------------------------

    def prune(
        self,
        *,
        now: float | None = None,
        dry_run: bool = False,
        job_ttl_s: float | None = None,
        result_ttl_s: float | None = None,
        cache_count_cap: int | None = None,
        cache_byte_cap: int | None = None,
        sweep_grace_s: float | None = None,
    ) -> PruneReport:
        """Retention/count/byte pruning with reference checks.

        Byte/count caps are enforced first (LRU eviction); TTL is then an age
        upper bound.  Terminal job/work metadata past retention is deleted.
        Artifact rows are only ever deleted when nothing references them and
        they were already marked sweepable in an earlier run (two-phase, so a
        filesystem sweep can run in between); unreferenced artifacts older
        than the sweep grace period are marked sweepable here.  Active or
        referenced rows are never deleted.  ``dry_run`` rolls back.
        """
        ts = self._now() if now is None else float(now)
        job_ttl = self.job_retention_s if job_ttl_s is None else float(job_ttl_s)
        result_ttl = self.result_retention_s if result_ttl_s is None else float(result_ttl_s)
        count_cap = self.cache_count_cap if cache_count_cap is None else int(cache_count_cap)
        byte_cap = self.cache_byte_cap if cache_byte_cap is None else int(cache_byte_cap)
        grace = self.sweep_grace_s if sweep_grace_s is None else float(sweep_grace_s)

        def _tx(conn: sqlite3.Connection) -> PruneReport:
            deleted_jobs: list[str] = []
            deleted_work: list[str] = []
            deleted_cache: list[int] = []
            sweepable: list[ArtifactRef] = []
            deleted_artifacts: list[str] = []

            # Cache caps first: count, then bytes (LRU by accessed_at).
            rows = conn.execute(
                "SELECT id, size_bytes FROM cache_entries"
                " ORDER BY accessed_at, id"
            ).fetchall()
            total_bytes = sum(int(row["size_bytes"]) for row in rows)
            drop: list[int] = []
            kept_bytes = total_bytes
            remaining = len(rows)
            for row in rows:
                over_count = remaining > count_cap
                over_bytes = kept_bytes > byte_cap
                if not (over_count or over_bytes):
                    break
                drop.append(int(row["id"]))
                kept_bytes -= int(row["size_bytes"])
                remaining -= 1
            for entry_id in drop:
                conn.execute("DELETE FROM cache_entries WHERE id = ?", (entry_id,))
                deleted_cache.append(entry_id)
            # TTL is an upper bound on age regardless of the caps above.
            for row in conn.execute(
                "SELECT id FROM cache_entries"
                " WHERE (expires_at IS NOT NULL AND expires_at < ?)"
                "    OR created_at < ?",
                (ts, ts - result_ttl),
            ):
                conn.execute(
                    "DELETE FROM cache_entries WHERE id = ?", (row["id"],)
                )
                deleted_cache.append(int(row["id"]))

            # Terminal job metadata past retention.
            for row in conn.execute(
                "SELECT id FROM jobs"
                " WHERE internal_state IN ('completed', 'failed', 'cancelled', 'expired')"
                "   AND finished_at IS NOT NULL AND finished_at < ?",
                (ts - job_ttl,),
            ):
                conn.execute("DELETE FROM jobs WHERE id = ?", (row["id"],))
                deleted_jobs.append(row["id"])

            # Terminal work past retention with no remaining job references.
            for row in conn.execute(
                "SELECT id FROM work_items"
                " WHERE state IN ('done', 'failed', 'cancelled', 'expired')"
                "   AND finished_at IS NOT NULL AND finished_at < ?",
                (ts - job_ttl,),
            ):
                referenced = conn.execute(
                    "SELECT 1 FROM jobs WHERE work_id = ? LIMIT 1", (row["id"],)
                ).fetchone()
                if referenced is not None:
                    continue
                conn.execute(
                    "DELETE FROM work_items WHERE id = ?", (row["id"],)
                )
                deleted_work.append(row["id"])

            # Artifacts: phase two deletes previously marked sweepable rows
            # (files swept in between); phase one marks unreferenced old rows.
            for row in conn.execute(
                "SELECT * FROM artifacts WHERE state = 'sweepable'"
            ):
                ref_id = row["id"]
                if _is_referenced(conn, ref_id):
                    continue  # revived by a new reference; keep the row
                conn.execute("DELETE FROM artifacts WHERE id = ?", (ref_id,))
                deleted_artifacts.append(ref_id)
            for row in conn.execute(
                "SELECT * FROM artifacts WHERE state = 'registered'"
            ):
                ref_id = row["id"]
                if _is_referenced(conn, ref_id):
                    continue
                if ts - row["created_at"] < grace:
                    continue
                conn.execute(
                    "UPDATE artifacts SET state = 'sweepable' WHERE id = ?", (ref_id,)
                )
                sweepable.append(_ref_from_row(row))

            # Expired rate-limit windows.
            cur = conn.execute(
                "DELETE FROM rate_limits WHERE expires_at < ?", (ts,)
            )
            deleted_rate_limits = cur.rowcount

            return PruneReport(
                deleted_jobs=tuple(deleted_jobs),
                deleted_work_items=tuple(deleted_work),
                deleted_cache_entries=tuple(deleted_cache),
                sweepable_artifacts=tuple(sweepable),
                deleted_artifacts=tuple(deleted_artifacts),
                deleted_rate_limits=deleted_rate_limits,
            )

        return self._executor.run_tx(_tx, commit=not dry_run)

    # -- cache entries -----------------------------------------------------

    def put_cache_entry(
        self,
        *,
        scope: str,
        output_key: str,
        schema_fingerprint: str,
        config_fingerprint: str,
        model_fingerprint: str,
        source_identity: Mapping | str,
        checksum: str,
        size_bytes: int,
        artifact_id: str | None = None,
        trusted: bool = True,
        now: float | None = None,
        ttl_s: float | None = None,
    ) -> CacheEntryRecord:
        """Store/replace verified result-cache metadata (idempotent upsert).

        Only ``trusted=True`` entries are served back by
        :meth:`get_cache_entry`: failed, partial, mock, or synthetic-acoustic
        results must never become trusted production cache entries.
        """
        ts = self._now() if now is None else float(now)
        ttl = self.result_retention_s if ttl_s is None else float(ttl_s)
        identity = (
            source_identity
            if isinstance(source_identity, str)
            else _dump(source_identity)
        )

        def _tx(conn: sqlite3.Connection) -> CacheEntryRecord:
            if artifact_id is not None:
                exists = conn.execute(
                    "SELECT state FROM artifacts WHERE id = ?", (artifact_id,)
                ).fetchone()
                if exists is None or exists["state"] == "deleted":
                    raise ArtifactNotRegistered(
                        f"cache artifact {artifact_id} is not registered"
                    )
            conn.execute(
                "INSERT INTO cache_entries"
                " (scope, output_key, schema_fingerprint, config_fingerprint,"
                "  model_fingerprint, source_identity, artifact_id, checksum,"
                "  size_bytes, state, created_at, accessed_at, expires_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(scope, output_key) DO UPDATE SET"
                "  schema_fingerprint = excluded.schema_fingerprint,"
                "  config_fingerprint = excluded.config_fingerprint,"
                "  model_fingerprint = excluded.model_fingerprint,"
                "  source_identity = excluded.source_identity,"
                "  artifact_id = excluded.artifact_id,"
                "  checksum = excluded.checksum,"
                "  size_bytes = excluded.size_bytes,"
                "  state = excluded.state,"
                "  created_at = excluded.created_at,"
                "  accessed_at = excluded.accessed_at,"
                "  expires_at = excluded.expires_at",
                (
                    scope,
                    output_key,
                    schema_fingerprint,
                    config_fingerprint,
                    model_fingerprint,
                    identity,
                    artifact_id,
                    checksum,
                    max(0, int(size_bytes)),
                    "verified" if trusted else "untrusted",
                    ts,
                    ts,
                    ts + ttl,
                ),
            )
            row = conn.execute(
                "SELECT * FROM cache_entries WHERE scope = ? AND output_key = ?",
                (scope, output_key),
            ).fetchone()
            return _cache_from_row(row)

        return self._executor.run_tx(_tx)

    def get_cache_entry(
        self,
        *,
        scope: str,
        output_key: str,
        now: float | None = None,
    ) -> CacheEntryRecord | None:
        """Verified cache lookup (expired/untrusted entries are misses)."""
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> CacheEntryRecord | None:
            row = conn.execute(
                "SELECT * FROM cache_entries WHERE scope = ? AND output_key = ?",
                (scope, output_key),
            ).fetchone()
            if row is None:
                return None
            if row["state"] != "verified":
                return None
            if row["expires_at"] is not None and row["expires_at"] < ts:
                return None  # expired stays a miss; pruning removes it later
            conn.execute(
                "UPDATE cache_entries SET accessed_at = ? WHERE id = ?", (ts, row["id"])
            )
            return replace(_cache_from_row(row), accessed_at=ts)

        return self._executor.run_tx(_tx)

    def invalidate_cache_entry(
        self,
        *,
        scope: str,
        output_key: str,
        entry_id: int | None = None,
    ) -> bool:
        """Remove one corrupt, expired-schema, or otherwise untrusted entry.

        Deleting the row releases its artifact reference; the ordinary two-
        phase artifact sweep still applies the configured crash-safety grace.
        """
        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "DELETE FROM cache_entries WHERE scope = ? AND output_key = ?"
                " AND (? IS NULL OR id = ?)",
                (scope, output_key, entry_id, entry_id),
            )
            return cur.rowcount == 1

        return self._executor.run_tx(_tx)

    def discard_cache_hit_job(
        self,
        job_id: str,
        owner: str,
        *,
        scope: str,
        output_key: str,
        entry_id: int,
    ) -> bool:
        """Drop a provisional hit job after its result artifact fails verify."""
        def _tx(conn: sqlite3.Connection) -> bool:
            row = conn.execute(
                "SELECT presentation FROM jobs"
                " WHERE id = ? AND owner = ? AND internal_state = 'completed'",
                (job_id, owner),
            ).fetchone()
            if row is None:
                return False
            presentation = _loads_dict(row["presentation"])
            if (
                not presentation.get("_cache_hit")
                or presentation.get("_cache_entry_id") != int(entry_id)
                or presentation.get("_cache_scope") != scope
                or presentation.get("_cache_output_key") != output_key
            ):
                return False
            conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            conn.execute(
                "DELETE FROM cache_entries WHERE id = ? AND scope = ? AND output_key = ?",
                (entry_id, scope, output_key),
            )
            return True

        return self._executor.run_tx(_tx)

    def record_download_failure(
        self,
        *,
        scope: str,
        request_key: str,
        reason: str = "download_failed",
        now: float | None = None,
        ttl_s: float = DEFAULT_NEGATIVE_CACHE_TTL_S,
    ) -> float:
        """Persist metadata-only, bounded backoff for transient download errors."""
        ts = self._now() if now is None else float(now)
        ttl = float(ttl_s)
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("negative cache ttl must be finite and positive")
        ttl = min(ttl, MAX_NEGATIVE_CACHE_TTL_S)
        key = _NEGATIVE_CACHE_PREFIX + str(request_key)
        metadata = _dump(
            {"kind": "transient_download_failure", "reason": safe_error(reason)}
        )

        def _tx(conn: sqlite3.Connection) -> float:
            conn.execute(
                "INSERT INTO cache_entries"
                " (scope, output_key, schema_fingerprint, config_fingerprint,"
                "  model_fingerprint, source_identity, artifact_id, checksum,"
                "  size_bytes, state, created_at, accessed_at, expires_at)"
                " VALUES (?, ?, 'negative', 'negative', 'negative', ?, NULL, '',"
                "  0, 'untrusted', ?, ?, ?)"
                " ON CONFLICT(scope, output_key) DO UPDATE SET"
                "  schema_fingerprint = 'negative', config_fingerprint = 'negative',"
                "  model_fingerprint = 'negative', source_identity = excluded.source_identity,"
                "  artifact_id = NULL, checksum = '', size_bytes = 0, state = 'untrusted',"
                "  created_at = excluded.created_at, accessed_at = excluded.accessed_at,"
                "  expires_at = excluded.expires_at",
                (scope, key, metadata, ts, ts, ts + ttl),
            )
            return ttl

        return self._executor.run_tx(_tx)

    def download_backoff_remaining(
        self,
        *,
        scope: str,
        request_key: str,
        now: float | None = None,
    ) -> float:
        """Return remaining negative backoff, or zero when none is live."""
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> float:
            row = conn.execute(
                "SELECT source_identity, expires_at FROM cache_entries"
                " WHERE scope = ? AND output_key = ? AND state = 'untrusted'",
                (scope, _NEGATIVE_CACHE_PREFIX + str(request_key)),
            ).fetchone()
            if row is None or row["expires_at"] is None:
                return 0.0
            try:
                metadata = json.loads(row["source_identity"])
            except (TypeError, ValueError):
                return 0.0
            if metadata.get("kind") != "transient_download_failure":
                return 0.0
            return max(0.0, min(MAX_NEGATIVE_CACHE_TTL_S, float(row["expires_at"]) - ts))

        return self._executor.run_tx(_tx)

    # -- rate limiting (bounded metadata) ---------------------------------

    def rate_limit(
        self,
        bucket: str,
        *,
        limit: int,
        window_s: float,
        now: float | None = None,
    ) -> RateLimitDecision:
        """Fixed-window rate-limit probe (durable across restarts)."""
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> RateLimitDecision:
            row = conn.execute(
                "SELECT * FROM rate_limits WHERE bucket = ?", (bucket,)
            ).fetchone()
            if row is None or row["expires_at"] <= ts:
                reset_at = ts + float(window_s)
                conn.execute(
                    "INSERT INTO rate_limits (bucket, window_start, count, expires_at)"
                    " VALUES (?, ?, 1, ?)"
                    " ON CONFLICT(bucket) DO UPDATE SET"
                    "  window_start = excluded.window_start,"
                    "  count = 1, expires_at = excluded.expires_at",
                    (bucket, ts, reset_at),
                )
                return RateLimitDecision(
                    allowed=limit >= 1,
                    bucket=bucket,
                    count=1,
                    limit=limit,
                    retry_after_s=0.0,
                    reset_at=reset_at,
                )
            count = int(row["count"]) + 1
            conn.execute(
                "UPDATE rate_limits SET count = ? WHERE bucket = ?", (count, bucket)
            )
            allowed = count <= limit
            return RateLimitDecision(
                allowed=allowed,
                bucket=bucket,
                count=count,
                limit=limit,
                retry_after_s=max(0.0, row["expires_at"] - ts) if not allowed else 0.0,
                reset_at=row["expires_at"],
            )

        return self._executor.run_tx(_tx)

    # -- operational counts ------------------------------------------------

    def queue_metrics(self, *, now: float | None = None) -> dict[str, int | float]:
        """Return aggregate queue depth and age without request identifiers."""
        ts = self._now() if now is None else float(now)

        def _tx(conn: sqlite3.Connection) -> dict[str, int | float]:
            row = conn.execute(
                "SELECT COUNT(*) AS depth, MIN(created_at) AS oldest"
                " FROM work_items WHERE state = 'queued'"
            ).fetchone()
            oldest = row["oldest"]
            return {
                "depth": int(row["depth"]),
                "oldest_age_s": max(0.0, ts - float(oldest)) if oldest is not None else 0.0,
            }

        return self._executor.run_tx(_tx)

    def jobs_ahead(self, work_id: str) -> int:
        """Advisory queue position: live work items queued before ``work_id``.

        Queue position is explicitly advisory (roadmap §4.3): it counts live
        (queued/claimed/running) work created before this one and is **not**
        a completion-time promise — the fair scheduler may serve other
        principals first, and no ETA history exists yet.
        """

        def _tx(conn: sqlite3.Connection) -> int:
            row = conn.execute(
                "SELECT created_at, id FROM work_items WHERE id = ?", (work_id,)
            ).fetchone()
            if row is None:
                return 0
            ahead = conn.execute(
                "SELECT COUNT(*) AS n FROM work_items"
                " WHERE state IN ('queued', 'claimed', 'running')"
                "   AND (created_at < ? OR (created_at = ? AND id < ?))",
                (row["created_at"], row["created_at"], row["id"]),
            ).fetchone()
            return int(ahead["n"])

        return self._executor.run_tx(_tx)

    def active_jobs(self, owner: str | None = None) -> int:
        """Active (admitted/queued/running) request count, optionally per owner."""

        def _tx(conn: sqlite3.Connection) -> int:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM jobs"
                " WHERE internal_state IN ('admitted', 'queued', 'running')"
                "   AND (? IS NULL OR owner = ?)",
                (owner, owner),
            ).fetchone()
            return int(row["n"])

        return self._executor.run_tx(_tx)

    def counts(self) -> dict[str, dict[str, int]]:
        """Bounded row counts by state (admin status)."""

        def _tx(conn: sqlite3.Connection) -> dict[str, dict[str, int]]:
            out: dict[str, dict[str, int]] = {}
            out["jobs"] = {
                str(row["k"]): int(row["n"])
                for row in conn.execute(
                    "SELECT internal_state AS k, COUNT(*) AS n FROM jobs"
                    " GROUP BY internal_state"
                )
            }
            out["work_items"] = {
                str(row["k"]): int(row["n"])
                for row in conn.execute(
                    "SELECT state AS k, COUNT(*) AS n FROM work_items GROUP BY state"
                )
            }
            out["artifacts"] = {
                str(row["k"]): int(row["n"])
                for row in conn.execute(
                    "SELECT state AS k, COUNT(*) AS n FROM artifacts GROUP BY state"
                )
            }
            out["cache_entries"] = {
                str(row["k"]): int(row["n"])
                for row in conn.execute(
                    "SELECT state AS k, COUNT(*) AS n FROM cache_entries GROUP BY state"
                )
            }
            out["totals"] = {
                "jobs": sum(out["jobs"].values()),
                "work_items": sum(out["work_items"].values()),
                "artifacts": sum(out["artifacts"].values()),
                "cache_entries": sum(out["cache_entries"].values()),
                "rate_limits": int(
                    conn.execute("SELECT COUNT(*) AS n FROM rate_limits").fetchone()["n"]
                ),
                "worker_locks": int(
                    conn.execute(
                        "SELECT COUNT(*) AS n FROM worker_locks"
                    ).fetchone()["n"]
                ),
            }
            return out

        return self._executor.run_tx(_tx)

    # -- shared helpers ----------------------------------------------------

    @staticmethod
    def _require_worker_lock(conn: sqlite3.Connection, worker: str, now: float) -> None:
        row = conn.execute(
            "SELECT owner, expires_at FROM worker_locks WHERE name = ?",
            (WORKER_LOCK_NAME,),
        ).fetchone()
        if row is None or row["owner"] != worker or row["expires_at"] <= now:
            raise WorkerLockError(
                f"worker {worker!r} does not hold the worker lock"
            )


@dataclass
class _ReconcileBuilder:
    """Mutable accumulator for the frozen :class:`ReconcileReport`."""

    requeued: list[str] = field(default_factory=list)
    failed_attempts_exhausted: list[str] = field(default_factory=list)
    failed_processing_deadline: list[str] = field(default_factory=list)
    finalized_publications: list[str] = field(default_factory=list)
    failed_publications: list[str] = field(default_factory=list)
    input_missing: list[str] = field(default_factory=list)
    expired_jobs: list[str] = field(default_factory=list)
    expired_work: list[str] = field(default_factory=list)
    closed_orphan_jobs: list[str] = field(default_factory=list)
    published_artifacts: list[str] = field(default_factory=list)

    def build(self) -> ReconcileReport:
        return ReconcileReport(
            requeued=tuple(self.requeued),
            failed_attempts_exhausted=tuple(self.failed_attempts_exhausted),
            failed_processing_deadline=tuple(self.failed_processing_deadline),
            finalized_publications=tuple(self.finalized_publications),
            failed_publications=tuple(self.failed_publications),
            input_missing=tuple(self.input_missing),
            expired_jobs=tuple(self.expired_jobs),
            expired_work=tuple(self.expired_work),
            closed_orphan_jobs=tuple(self.closed_orphan_jobs),
            published_artifacts=tuple(self.published_artifacts),
        )


def _is_referenced(conn: sqlite3.Connection, ref_id: str) -> bool:
    row = conn.execute(
        "SELECT EXISTS("
        " SELECT 1 FROM jobs"
        "  WHERE input_artifact_id = ? OR result_artifact_id = ?"
        " UNION ALL"
        " SELECT 1 FROM work_items"
        "  WHERE input_artifact_id = ? OR result_artifact_id = ?"
        " UNION ALL"
        " SELECT 1 FROM cache_entries WHERE artifact_id = ?"
        ") AS found",
        (ref_id, ref_id, ref_id, ref_id, ref_id),
    ).fetchone()
    return bool(row["found"])


def _resolve_limit_defaults(**overrides: float | int | None) -> dict[str, float | int]:
    """Fill unset limits from :mod:`ttml_fixer.config` (the limits source)."""
    missing = {name for name, value in overrides.items() if value is None}
    if not missing:
        return {name: value for name, value in overrides.items() if value is not None}
    from ttml_fixer import config  # stdlib-only; lazy so tests can inject values

    resolved = config.settings()
    mapping = {
        "lease_ttl_s": "lease_ttl_s",
        "max_attempts": "work_max_attempts",
        "worker_lock_ttl_s": "worker_lock_ttl_s",
        "queue_wait_deadline_s": "queue_wait_deadline_s",
        "processing_deadline_s": "processing_deadline_s",
        "job_retention_s": "job_retention_s",
        "result_retention_s": "result_retention_s",
        "cache_count_cap": "cache_entry_count_cap",
        "cache_byte_cap": "result_cache_max_bytes",
        "sweep_grace_s": "artifact_sweep_grace_s",
    }
    out: dict[str, float | int] = {}
    for name, value in overrides.items():
        if value is not None:
            out[name] = value
        else:
            out[name] = resolved.values[mapping[name]]
    return out
