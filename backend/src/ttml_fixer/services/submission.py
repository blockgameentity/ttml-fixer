"""Durable submission service: one request identity for upload and search.

Roadmap R3.1/R3.4/R3.5 (§4.1, §4.3).  Both HTTP entry points submit through
this service; it owns request identity and the durable lifecycle:

State flow
----------

``reserve -> spool -> validate -> admit (one durable transaction) -> ack``
``-> dispatcher claims work (fair round-robin) -> pipeline entry``
``-> result artifact published -> terminal state``

* The acknowledgement is returned only after safe spooling **and** durable
  queue admission (request row + input artifact reference + queue slot in
  one transaction) — never after model execution.
* One request has exactly **one** public job ID (the durable ``jobs.id``).
  Search download/processing reuses that single identity: the submission
  path downloads and then calls the pipeline entry once, instead of the
  legacy ``process_from_search`` behaviour that created a second inner
  authoritative job and copied its fields back.  The pipeline's in-memory
  job (if any) is an implementation detail and is never exposed.
* Duplicate requests for the same ``(scope, work_key)`` join the live work
  item as subscribers (UNIQUE live index in the job store); subscribers
  consume quota exactly like new work, so deduplication is not a bypass.
* A durable cache lookup runs transactionally before queue admission, after
  authorization, request-rate and worker-headroom checks. Cache hits get a
  separate owner-authorized completed job and bypass execution capacity; the
  referenced artifact is checksummed and its result trust-checked before the
  acknowledgement. Corrupt entries are invalidated and treated as misses.
* Verified completion publishes durable cache metadata atomically with the
  terminal work transition. The legacy result-cache/recording index is still
  written for ``/api/result-by-recording`` compatibility.
* A client disconnect cancels only the request task: durable work that
  already passed admission keeps running for its subscribers.  The upload
  reservation is released and partial spool cleaned on every failure path
  (disconnect, validation failure, timeout, failed durable commit).

Durable polling
---------------

Job handles are persisted in the job store, so ``/api/status/{id}`` works
after an API restart until the documented metadata expiry
(``TTML_FIXER_JOB_RETENTION_S``).  Completion is bound to the
originally-submitted recording/version identity and the owning principal
(the identity is fingerprinted into the job row; stale-result protection
builds on it in R8.6).

This module must import with the offline test guard armed: the heavy
pipeline/downloader imports happen lazily inside the module-level seams
(``call_pipeline_process_audio`` / ``call_download_and_verify``) that tests
monkeypatch with fakes.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ttml_fixer.services import admission as admission_mod
from ttml_fixer.services import artifact_store, job_store

logger = logging.getLogger(__name__)

__all__ = [
    "PRINCIPAL_HEADER",
    "JobView",
    "SubmissionAck",
    "SubmissionService",
    "call_download_and_verify",
    "call_download_cleanup",
    "call_pipeline_process_audio",
    "get_service",
    "process_now",
    "reset_service",
    "set_service",
    "submit_search",
    "submit_upload",
]

#: Header a client may send to identify itself.  Temporary groundwork for
#: R8 authentication: without it every caller shares the ``anonymous``
#: principal (preserving legacy localhost behaviour).  Not authorization.
PRINCIPAL_HEADER = "x-ttml-fixer-principal"

#: Hard bound on client-supplied principal strings (sanitised server-side).
MAX_PRINCIPAL_LENGTH = 128

#: Defensive bound on persisted request text (lyrics/sentences JSON) kept
#: in the ``work_items.normalized_inputs`` row; larger payloads must be
#: rejected by the validation layer before submission.
MAX_PERSISTED_INPUT_CHARS = 256 * 1024

#: Acknowledgement messages preserved from the legacy HTTP contract.
UPLOAD_MESSAGE = "Processing started"
SEARCH_MESSAGE = "Downloading and processing"


# ---------------------------------------------------------------------------
# Module-level seams (lazy heavy imports; monkeypatched by tests)
# ---------------------------------------------------------------------------


async def call_pipeline_process_audio(
    file_bytes: bytes,
    lyrics: str | None = None,
    sentences: list[dict] | None = None,
    context: Any | None = None,
) -> Any:
    """Awaited internal pipeline entry point (compat with direct callers).

    This is the single pipeline invocation the submission path makes per
    work item; ``services.pipeline.process_audio`` creates exactly one
    internal job here (the ``process_from_search`` double-inner-job path is
    deliberately not used).
    """
    from ttml_fixer.services import pipeline

    return await pipeline.process_audio(file_bytes, lyrics, sentences, context=context)


async def call_download_and_verify(query: str, duration_ms: int | None, **kwargs: Any) -> Any:
    """Search+download seam (same contract as ``downloader.download_and_verify``)."""
    from ttml_fixer.services import downloader

    return await downloader.download_and_verify(query, duration_ms, **kwargs)


async def call_download_cleanup(workdir: Any) -> None:
    """Download workdir cleanup seam."""
    from ttml_fixer.services import downloader

    await downloader.cleanup_dir(workdir)


def _validation() -> Any:
    """Late-bound sibling validation module (``ttml_fixer.services.validation``).

    Kept behind one seam so this module imports without it and tests can
    substitute a deterministic stub; the real module provides magic-byte
    container sniffing and request/lyrics/sentence limit validation.
    """
    import importlib

    return importlib.import_module("ttml_fixer.services.validation")


async def process_now(
    file_bytes: bytes,
    lyrics: str | None = None,
    sentences: list[dict] | None = None,
    context: Any | None = None,
) -> Any:
    """Await one upload through the pipeline to completion (compat entry)."""
    return await call_pipeline_process_audio(file_bytes, lyrics, sentences, context)


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubmissionAck:
    """Acknowledgement returned after spooling + durable queue admission."""

    id: str
    message: str
    status: str = "pending"
    queue: dict | None = None

    def as_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {"id": self.id, "message": self.message}
        if self.queue is not None:
            body["queue"] = self.queue
        return body


@dataclass(frozen=True)
class JobView:
    """Durable read model for one owner-visible job.

    ``body`` is the legacy full response (all historical fields) plus the
    additive ``terminal_reason`` and ``queue`` metadata; ``summary`` is the
    optional compact poll payload.  ``etag`` changes whenever the durable
    state or result changes, enabling 304s on unchanged polls.
    """

    job: job_store.JobRecord
    result: dict | None
    queue: dict
    etag: str
    body: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalize_principal(raw: str | None) -> str:
    """Sanitise a client-supplied principal into a bounded safe token."""
    text = (raw or "").strip()
    cleaned = "".join(ch for ch in text if ch.isprintable())
    cleaned = cleaned[:MAX_PRINCIPAL_LENGTH].strip()
    return cleaned or "anonymous"


def _bounded_text(value: Any, limit: int = 4096) -> str:
    return str(value or "")[:limit]


def _context_json(context: Any | None) -> dict:
    if context is None:
        return {}
    dump = getattr(context, "model_dump", None)
    if dump is not None:
        return dict(dump(mode="json", by_alias=True, exclude_none=True))
    return dict(context)


def _bounded_integer(value: Any, *, default: int = 0) -> int:
    """Convert untrusted presentation numbers without allowing request errors."""
    if isinstance(value, bool):
        return default
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(-(2**31), min(2**31 - 1, result))


def _bounded_inputs(payload: dict) -> dict:
    """Bound the complete nested normalized-input row, not just top-level strings."""
    budget = [MAX_PERSISTED_INPUT_CHARS]
    dropped = object()

    def bound(value: Any, depth: int = 0) -> Any:
        if budget[0] <= 0 or depth > 8:
            return dropped
        if isinstance(value, str):
            bounded = value[: budget[0]]
            budget[0] -= len(bounded)
            return bounded
        if isinstance(value, Mapping):
            mapping_output: dict[str, Any] = {}
            for index, (key, item) in enumerate(value.items()):
                if index >= 512 or budget[0] <= 0:
                    break
                bounded_key = str(key)[:128]
                budget[0] -= len(bounded_key)
                if budget[0] <= 0:
                    break
                bounded_item = bound(item, depth + 1)
                if bounded_item is not dropped:
                    mapping_output[bounded_key] = bounded_item
            return mapping_output
        if isinstance(value, (list, tuple)):
            list_output: list[Any] = []
            for item in value[:512]:
                if budget[0] <= 0:
                    break
                bounded_item = bound(item, depth + 1)
                if bounded_item is not dropped:
                    list_output.append(bounded_item)
            return list_output
        if value is None or isinstance(value, (bool, int, float)):
            return value
        return bound(str(value), depth + 1)

    bounded = bound(payload)
    return bounded if isinstance(bounded, dict) else {}


def _to_fs_ref(ref: Any) -> artifact_store.ArtifactRef:
    """Convert a job-store artifact reference to the filesystem one."""
    return artifact_store.ArtifactRef(
        str(ref.id), str(ref.path_token), str(ref.sha256), int(ref.size),
        str(getattr(ref, "kind", "input")),
    )


def _to_job_ref(ref: Any) -> job_store.ArtifactRef:
    """Convert a filesystem artifact reference to the job-store one."""
    return job_store.ArtifactRef(
        str(ref.id), str(ref.path_token), str(ref.sha256), int(ref.size),
        str(getattr(ref, "kind", "input")),
    )


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class SubmissionService:
    """One durable submission path for both HTTP APIs.

    Args:
        store: Durable :class:`job_store.JobStore` (admission, claims, state).
        artifacts: Crash-safe :class:`artifact_store.ArtifactStore` spool.
        admission: :class:`admission_mod.AdmissionController` (reservations
            and atomic quota admission).  Built from ``store``/``artifacts``
            when omitted.
        settings: Resolved :mod:`ttml_fixer.config` settings (limits).
        clock: Zero-arg unix-seconds callable (tests inject fakes).
        max_parallel: Concurrent pipeline executions (defaults to the
            ``max_concurrent_jobs`` setting).
    """

    def __init__(
        self,
        store: job_store.JobStore,
        artifacts: artifact_store.ArtifactStore,
        admission: admission_mod.AdmissionController | None = None,
        *,
        settings: Any | None = None,
        clock: Callable[[], float] | None = None,
        max_parallel: int | None = None,
        worker_id: str | None = None,
    ) -> None:
        self._store = store
        self._artifacts = artifacts
        self._admission = admission or admission_mod.AdmissionController(
            store, artifacts, settings=settings, clock=clock
        )
        self._settings = settings
        self._time: Callable[[], float] = clock if clock is not None else time.time
        self._max_parallel = (
            int(max_parallel)
            if max_parallel is not None
            else int(self._setting("max_concurrent_jobs", 1))
        )
        self._worker_id = worker_id or f"api-inline-{os.getpid()}"
        self._admit_seq = 0
        self._active = 0
        self._closed = False
        self._dispatcher: asyncio.Task | None = None
        self._exec_tasks: set[asyncio.Task] = set()
        self._sem = asyncio.Semaphore(max(1, self._max_parallel))
        #: Compatibility test seam; durable cache lookups use JobStore's
        #: transactional cache/work admission path below.
        self.cache_lookup: Callable[..., dict | None] | None = None

    # -- configuration -----------------------------------------------------

    def _setting(self, name: str, default: Any) -> Any:
        if self._settings is not None:
            return getattr(self._settings, name, default)
        from ttml_fixer import config

        self._settings = config.settings()
        return getattr(self._settings, name, default)

    def _execution_mode(self) -> str:
        """Resolved execution mode; test settings without this field stay legacy."""
        mode = getattr(self._settings, "execution_mode", None) if self._settings is not None else None
        if mode in {"in_process", "worker"}:
            return mode
        from ttml_fixer import config

        return config.settings().execution_mode

    def _check_worker_headroom(self) -> None:
        """Interlock admission only on a fresh explicit unsafe worker report."""
        if self._execution_mode() != "worker":
            return
        from ttml_fixer import config

        self._admission.require_worker_headroom(config.read_worker_state())

    @property
    def execution_mode(self) -> str:
        """How this API process executes work: ``in_process`` or ``worker``."""
        return self._execution_mode()

    @property
    def enqueue_only(self) -> bool:
        """True in worker mode: admit durably, never claim or execute here."""
        return self._execution_mode() == "worker"

    @property
    def store(self) -> job_store.JobStore:
        return self._store

    @property
    def artifacts(self) -> artifact_store.ArtifactStore:
        return self._artifacts

    @property
    def admission(self) -> admission_mod.AdmissionController:
        return self._admission

    # -- lifecycle ---------------------------------------------------------

    async def startup(self) -> None:
        """Startup reconciliation (stale leases, orphans) on the DB thread."""
        store = self._store
        artifacts = self._artifacts

        def _reconcile() -> job_store.ReconcileReport:
            def _verify(ref: job_store.ArtifactRef) -> bool:
                return artifacts.verify(_to_fs_ref(ref))

            return store.reconcile(verify_artifact=_verify)

        try:
            report = await asyncio.to_thread(_reconcile)
        except Exception:  # noqa: BLE001 - startup must not kill the API
            logger.exception("submission startup reconciliation failed")
            return
        if report.total:
            logger.info("submission startup reconciliation: %s", report)

    def close(self) -> None:
        """Stop dispatching; durable state is left for restart recovery."""
        self._closed = True

    # -- submission --------------------------------------------------------

    async def submit_upload(
        self,
        file_bytes: bytes,
        lyrics: str | None = None,
        sentences: Sequence[Mapping[str, Any]] | None = None,
        context: Any | None = None,
        *,
        principal: str | None = None,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> SubmissionAck:
        """Spool, validate, and durably admit one uploaded recording.

        The acknowledgement is returned after spooling and the durable
        admission transaction only — processing runs detached.  The
        temporary upload reservation is released on every exit path.
        """
        self._check_worker_headroom()
        owner = normalize_principal(principal)
        await self._check_request_rate(owner)
        data = bytes(file_bytes)
        if not data:
            raise admission_mod.AdmissionError(
                "The uploaded file is empty.",
                retry_after_s=None,
            )
        if len(data) > self._admission.max_upload_bytes:
            raise admission_mod.PayloadTooLargeError()

        reservation = self._admission.reserve_upload(len(data))
        try:
            ref = await asyncio.to_thread(
                self._artifacts.put_stream,
                io.BytesIO(data),
                self._admission.max_upload_bytes,
            )
            await self._validate_upload(
                data, filename=filename, content_type=content_type,
                lyrics=lyrics, sentences=sentences,
            )
            registered = await asyncio.to_thread(
                self._store.register_artifact, _to_job_ref(ref)
            )
            context_json = _context_json(context)
            identity = {
                "content_sha256": ref.sha256,
                "title": _bounded_text(context_json.get("title")),
                "spotify_uri": _bounded_text(context_json.get("spotifyUri")),
                "provider_recording_id": _bounded_text(
                    context_json.get("providerRecordingId")
                ),
                "version_tags": list(context_json.get("versionTags") or []),
            }
            cache_envelope, pipeline_identity = await self._upload_identity(
                owner,
                ref.sha256,
                lyrics=lyrics,
                sentences=list(sentences or []),
                context=context_json,
            )
            fingerprint = cache_envelope["key"]
            cache_request = self._cache_request(
                owner=owner,
                kind="upload",
                envelope=cache_envelope,
                pipeline=pipeline_identity,
                lyrics=lyrics,
                sentences=list(sentences or []),
                context=context_json,
                lookup_key=cache_envelope["key"],
                cacheable=bool(cache_envelope.get("cacheable")),
            )
            inputs = _bounded_inputs(
                {
                    "mode": "upload",
                    "content_sha256": ref.sha256,
                    "lyrics": lyrics or "",
                    "sentences": list(sentences or []),
                    "context": context_json,
                    "cache_request": cache_request,
                }
            )
            ack = await self._admit(
                owner=owner,
                kind="upload",
                work_key=f"upload:{fingerprint}",
                fingerprint=fingerprint,
                identity=identity,
                inputs=inputs,
                input_ref=registered,
                context=context,
                message=UPLOAD_MESSAGE,
                scope=self._work_scope(owner),
                cache_request=cache_request,
            )
            return ack
        finally:
            self._admission.release(reservation)

    async def submit_search(
        self,
        *,
        principal: str | None = None,
        query: str | None = None,
        duration_ms: int | None = None,
        lyrics: str | None = None,
        sentences: Sequence[Mapping[str, Any]] | None = None,
        title: str | None = None,
        artist: str | None = None,
        artists: Sequence[str] | None = None,
        album: str | None = None,
        spotify_uri: str | None = None,
        context: Any | None = None,
        version_tags: Sequence[str] | None = None,
    ) -> SubmissionAck:
        """Durably admit one search-driven request (download + processing).

        The submission service owns the request identity: download and
        processing report into the same durable job and the same single
        pipeline invocation (no second authoritative inner job).
        """
        self._check_worker_headroom()
        owner = normalize_principal(principal)
        await self._check_request_rate(owner)
        artist_list = list(artists or [])
        if artist and artist not in artist_list:
            artist_list.insert(0, artist)
        context_json = _context_json(context)
        title_value = title or context_json.get("title")
        album_value = album or context_json.get("album")
        duration_value = duration_ms or context_json.get("durationMs")
        uri_value = spotify_uri or context_json.get("spotifyUri")
        recording_id = str(
            context_json.get("providerRecordingId") or ""
        ).strip()
        version_value = list(version_tags or context_json.get("versionTags") or [])
        search_query = query or " ".join(
            str(value)
            for value in [title_value, *artist_list, album_value]
            if value
        )
        if not search_query:
            raise ValueError("track title or search query is required")

        await self._validate_search(
            search_query, lyrics=lyrics, sentences=sentences
        )
        identity = {
            "query": _bounded_text(search_query, 1024),
            "title": _bounded_text(title_value),
            "artists": [_bounded_text(a, 256) for a in artist_list[:16]],
            "album": _bounded_text(album_value),
            "duration_ms": duration_value,
            "spotify_uri": _bounded_text(uri_value),
            "provider_recording_id": _bounded_text(recording_id),
            "version_tags": [_bounded_text(t, 64) for t in version_value[:16]],
        }
        cache_envelope, pipeline_identity = await self._search_identity(
            owner,
            search_query,
            recording_identity={
                "spotify_uri": uri_value,
                "provider_recording_id": recording_id,
                "isrc": context_json.get("isrc"),
                "title": title_value,
                "artists": artist_list,
                "album": album_value,
                "duration_ms": duration_value,
                "version_tags": version_value,
            },
            lyrics=lyrics,
            sentences=list(sentences or []),
            context=context_json,
        )
        fingerprint = cache_envelope["key"]
        stable_recording_id = bool(
            identity.get("spotify_uri")
            or identity.get("provider_recording_id")
            or context_json.get("isrc")
        )
        cache_request = self._cache_request(
            owner=owner,
            kind="search",
            envelope=cache_envelope,
            pipeline=pipeline_identity,
            lyrics=lyrics,
            sentences=list(sentences or []),
            context=context_json,
            lookup_key=f"search-request:{cache_envelope['key']}",
            cacheable=bool(cache_envelope.get("cacheable")) and stable_recording_id,
        )
        cache_request["negative_cache_key"] = cache_envelope["key"]
        inputs = _bounded_inputs(
            {
                "mode": "search",
                "query": search_query,
                "duration_ms": duration_value,
                "lyrics": lyrics or "",
                "sentences": list(sentences or []),
                "title": title_value,
                "artists": artist_list,
                "album": album_value,
                "spotify_uri": uri_value,
                "provider_recording_id": recording_id,
                "version_tags": version_value,
                "isrc": context_json.get("isrc"),
                "context": context_json,
                "cache_request": cache_request,
            }
        )
        return await self._admit(
            owner=owner,
            kind="search",
            work_key=f"search:{fingerprint}",
            fingerprint=fingerprint,
            identity=identity,
            inputs=inputs,
            input_ref=None,
            context=context,
            message=SEARCH_MESSAGE,
            scope=self._work_scope(owner),
            cache_request=cache_request,
        )

    # -- admission core ----------------------------------------------------

    async def check_surface_rate(self, principal: str | None, surface: str) -> None:
        """Apply a durable per-principal rate limit to an API surface."""
        defaults = {
            "poll": 600,
            "download": 60,
            "feedback": 20,
            "cancel": 60,
            "result_lookup": 120,
        }
        if surface not in defaults:
            raise ValueError("unknown rate-limit surface")
        owner = normalize_principal(principal)
        env_name = f"TTML_FIXER_{surface.upper()}_RATE_LIMIT_PER_MINUTE"
        raw_limit = os.environ.get(env_name)
        try:
            limit = int(raw_limit) if raw_limit is not None else defaults[surface]
        except (TypeError, ValueError):
            limit = defaults[surface]
        limit = max(1, min(1_000_000, limit))
        bucket = f"{surface}:" + hashlib.sha256(owner.encode("utf-8")).hexdigest()
        decision = await asyncio.to_thread(
            self._store.rate_limit, bucket, limit=limit, window_s=60.0
        )
        if not decision.allowed:
            raise admission_mod.RequestRateLimitError(
                retry_after_s=decision.retry_after_s
            )

    async def _check_request_rate(self, owner: str) -> None:
        """Apply a durable per-principal request limit before any cache path.

        Keep the fallback high enough for subscriber bursts; deployments can
        supply ``submit_rate_limit_per_minute`` without changing the public
        configuration surface. Cache hits are still subject to this check.
        """
        from ttml_fixer.metrics import increment

        increment("submission_requests_total")
        limit = max(1, min(1_000_000, int(self._setting("submit_rate_limit_per_minute", 1000))))
        bucket = "submission:" + hashlib.sha256(owner.encode("utf-8")).hexdigest()
        decision = await asyncio.to_thread(
            self._store.rate_limit, bucket, limit=limit, window_s=60.0
        )
        if not decision.allowed:
            raise admission_mod.RequestRateLimitError(
                retry_after_s=decision.retry_after_s
            )

    async def _pipeline_identity(self) -> tuple[Any, dict]:
        """Resolve output-affecting config without loading model weights."""
        from ttml_fixer.services import cache_identity

        try:
            pipeline = await asyncio.to_thread(cache_identity.pipeline_identity)
            if not isinstance(pipeline, dict):
                raise TypeError("pipeline identity must be an object")
        except Exception:  # noqa: BLE001 - identity failure disables caching only
            logger.warning("cache identity could not be resolved; result caching disabled")
            pipeline = {
                "schema": {"cache_identity": 1, "pipeline": 0, "result": 0},
                "configuration": {},
                "models": {},
                "models_resolved": False,
                "device_resolved": False,
                "cacheable": False,
            }
        return cache_identity, pipeline

    async def _upload_identity(
        self,
        owner: str,
        content_sha256: str,
        *,
        lyrics: str | None,
        sentences: Any,
        context: Mapping[str, Any],
    ) -> tuple[dict, dict]:
        identity_mod, pipeline = await self._pipeline_identity()
        recording = self._recording_identity(context)
        envelope = identity_mod.upload_work_identity(
            owner=owner,
            content_sha256=content_sha256,
            recording_identity=recording,
            lyrics=lyrics,
            sentences=sentences,
            source_lines=context.get("sourceLines") or [],
            lyrics_level=context.get("lyricsLevel"),
            locale=context.get("locale"),
            pipeline=pipeline,
        )
        return envelope, pipeline

    async def _search_identity(
        self,
        owner: str,
        query: str,
        *,
        recording_identity: Mapping[str, Any],
        lyrics: str | None,
        sentences: Any,
        context: Mapping[str, Any],
    ) -> tuple[dict, dict]:
        identity_mod, pipeline = await self._pipeline_identity()
        envelope = identity_mod.search_request_identity(
            owner=owner,
            query=query,
            recording_identity=recording_identity,
            lyrics=lyrics,
            sentences=sentences,
            source_lines=context.get("sourceLines") or [],
            lyrics_level=context.get("lyricsLevel"),
            locale=context.get("locale"),
            provider_policy=identity_mod.default_provider_policy(),
            pipeline=pipeline,
        )
        return envelope, pipeline

    @staticmethod
    def _recording_identity(context: Mapping[str, Any]) -> dict:
        """Translate the public TrackContext aliases to canonical identity fields."""
        return {
            "spotify_uri": context.get("spotifyUri"),
            "spotify_id": context.get("spotifyId"),
            "isrc": context.get("isrc"),
            "provider_recording_id": context.get("providerRecordingId"),
            "title": context.get("title"),
            "artists": context.get("artists") or [],
            "album": context.get("album"),
            "duration_ms": context.get("durationMs"),
            "disc_number": context.get("discNumber"),
            "track_number": context.get("trackNumber"),
            "version_tags": context.get("versionTags") or [],
            "explicit": context.get("explicit"),
        }

    @staticmethod
    def _cache_request(
        *,
        owner: str,
        kind: str,
        envelope: Mapping[str, Any],
        pipeline: Mapping[str, Any],
        lyrics: str | None,
        sentences: Any,
        context: Mapping[str, Any],
        lookup_key: str,
        cacheable: bool,
    ) -> dict:
        identity = envelope.get("identity")
        identity = identity if isinstance(identity, Mapping) else {}
        return {
            "cacheable": bool(cacheable),
            "kind": kind,
            "owner": owner,
            "scope": envelope.get("scope"),
            "lookup_key": lookup_key,
            "request_key": envelope.get("key"),
            "schema_fingerprint": envelope.get("schema_fingerprint"),
            "config_fingerprint": envelope.get("config_fingerprint"),
            "model_fingerprint": envelope.get("model_fingerprint"),
            "source_identity": envelope.get("source_identity"),
            "negative_cache_key": envelope.get("key") if kind == "search" else None,
            "identity": dict(identity),
            "pipeline": dict(pipeline),
            "recording_identity": dict(identity.get("recording") or {}),
            "lyrics": lyrics or "",
            "sentences": list(sentences or []),
            "source_lines": list(context.get("sourceLines") or []),
            "lyrics_level": context.get("lyricsLevel"),
            "locale": context.get("locale"),
            "shareable": False,
        }

    @staticmethod
    def _work_scope(owner: str) -> str:
        # Keep round-robin scheduling stable by principal; durable cache rows
        # use their separately pseudonymized scope from cache_identity.
        if owner.casefold() not in {"", "anonymous", "anon", "guest", "none", "null"}:
            return f"owner:{owner}"
        # Anonymous callers have no stable owner identity; never coalesce or
        # persist their results under a cross-request cache scope.
        return f"request:{uuid.uuid4().hex}:{hashlib.sha256(owner.encode()).hexdigest()[:12]}"

    @staticmethod
    def _cache_lookup_spec(cache_request: Mapping[str, Any] | None) -> dict | None:
        if (
            not cache_request
            or cache_request.get("cacheable") is not True
            or cache_request.get("kind") == "search"
        ):
            # A pre-download request fingerprint can coalesce private work,
            # but it cannot authorize a completed-result hit before the
            # provider's selected media bytes have been verified.
            return None
        pipeline = cache_request.get("pipeline")
        if not isinstance(pipeline, Mapping):
            return None
        envelope_source = cache_request.get("source_identity")
        source_sha = None
        if isinstance(envelope_source, Mapping):
            source_sha = envelope_source.get("content_sha256")
        return {
            "scope": cache_request.get("scope"),
            "output_key": cache_request.get("lookup_key"),
            "schema_fingerprint": cache_request.get("schema_fingerprint"),
            "config_fingerprint": cache_request.get("config_fingerprint"),
            "model_fingerprint": cache_request.get("model_fingerprint"),
            "source_sha256": source_sha,
        }

    def _read_cache_candidate(
        self, entry: job_store.CacheEntryRecord | None
    ) -> dict | None:
        """Verify artifact bytes and strict result trust before serving a hit."""
        if entry is None or not entry.artifact_id:
            return None
        ref = self._store.get_artifact(entry.artifact_id)
        if (
            ref is None
            or ref.sha256 != entry.checksum
            or int(ref.size) != int(entry.size_bytes)
        ):
            return None
        try:
            fs_ref = _to_fs_ref(ref)
            if not self._artifacts.verify(fs_ref):
                return None
            reader = self._artifacts.open_read(fs_ref)
            with reader:
                raw = reader.read(32 * 1024 * 1024 + 1)
            if len(raw) > 32 * 1024 * 1024:
                return None
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                return None
            from ttml_fixer.services import cache_identity

            if not cache_identity.cache_eligibility(parsed):
                return None
            try:
                source = json.loads(entry.source_identity)
            except (TypeError, ValueError):
                return None
            if not isinstance(source, dict):
                return None
            if isinstance(source.get("source_identity"), dict):
                source = source["source_identity"]
            content_sha = source.get("content_sha256")
            if not isinstance(content_sha, str) or len(content_sha) != 64:
                return None
            return parsed
        except Exception:  # noqa: BLE001 - every cache read fault is a miss
            logger.warning("durable cache artifact %s failed verification", entry.artifact_id)
            return None

    async def _validate_upload(
        self,
        data: bytes,
        *,
        filename: str | None,
        content_type: str | None,
        lyrics: str | None,
        sentences: Sequence[Mapping[str, Any]] | None,
    ) -> None:
        validation = _validation()
        limits = validation.default_limits()
        await asyncio.to_thread(
            validation.validate_upload, filename, content_type, data, limits=limits
        )
        if lyrics:
            await asyncio.to_thread(validation.validate_lyrics, lyrics, limits=limits)
        if sentences:
            await asyncio.to_thread(
                validation.validate_sentence_windows, list(sentences), limits=limits
            )

    async def _validate_search(
        self,
        query: str,
        *,
        lyrics: str | None,
        sentences: Sequence[Mapping[str, Any]] | None,
    ) -> None:
        validation = _validation()
        limits = validation.default_limits()
        await asyncio.to_thread(
            validation.validate_search_request, query, None, limits=limits
        )
        if lyrics:
            await asyncio.to_thread(validation.validate_lyrics, lyrics, limits=limits)
        if sentences:
            await asyncio.to_thread(
                validation.validate_sentence_windows, list(sentences), limits=limits
            )

    async def _admit(
        self,
        *,
        owner: str,
        kind: str,
        work_key: str,
        fingerprint: str,
        identity: dict,
        inputs: dict,
        input_ref: Any | None,
        context: Any | None,
        message: str,
        scope: str,
        cache_request: Mapping[str, Any],
    ) -> SubmissionAck:
        cache_lookup = self._cache_lookup_spec(cache_request)
        negative_key = (
            str(cache_request.get("negative_cache_key"))
            if cache_request.get("scope") and cache_request.get("negative_cache_key")
            else None
        )
        offset_ms = _bounded_integer(
            _context_json(context).get("clientPlaybackOffsetMs")
        )
        presentation = {
            "mode": kind,
            "request_fingerprint": fingerprint,
            "message": message,
            "client_playback_offset_ms": offset_ms,
            "recording_id": identity.get("provider_recording_id") or None,
            "title": identity.get("title"),
            "submitted": identity,
        }
        # Re-check headroom at the durable-commit point. The cache-hit branch
        # below never claims queue or execution capacity.
        self._check_worker_headroom()
        # Transactionally inspect the durable cache and live-work index before
        # queue admission. The artifact is verified outside SQLite before the
        # cache-hit job is acknowledged.
        admission = await asyncio.to_thread(
            self._admission.admit,
            principal=owner,
            work_key=work_key,
            kind=kind,
            presentation=presentation,
            normalized_inputs=inputs,
            input_ref=input_ref,
            scope=scope,
            cache_lookup=cache_lookup,
            negative_cache_key=negative_key,
        )
        if admission.cache_hit:
            cached_result = await asyncio.to_thread(
                self._read_cache_candidate, admission.cache_entry
            )
            if cached_result is not None:
                from ttml_fixer.metrics import increment

                increment("cache_hits_total")
                return SubmissionAck(
                    id=admission.job_id,
                    message=message,
                    status="completed",
                    queue=self._queue_meta_simple("completed"),
                )
            entry = admission.cache_entry
            if entry is not None:
                await asyncio.to_thread(
                    self._store.discard_cache_hit_job,
                    admission.job_id,
                    owner,
                    scope=entry.scope,
                    output_key=entry.output_key,
                    entry_id=entry.id,
                )
            # A corrupt cache row is a miss. Retry the exact same admission
            # transaction without that candidate; live work can still be joined.
            self._check_worker_headroom()
            admission = await asyncio.to_thread(
                self._admission.admit,
                principal=owner,
                work_key=work_key,
                kind=kind,
                presentation=presentation,
                normalized_inputs=inputs,
                input_ref=input_ref,
                scope=scope,
                cache_lookup=None,
                negative_cache_key=negative_key,
            )
        # Re-check headroom at the durable queue-commit point. A verified
        # cache hit returns above and never consumes worker/queue capacity.
        self._check_worker_headroom()
        if not admission.work_created:
            from ttml_fixer.metrics import increment

            increment("singleflight_joins_total")
        self._admit_seq += 1
        # Legacy in-process mode keeps the detached dispatcher. In worker mode
        # this API process is enqueue-only: the separate worker service owns
        # every claim and execution, including across API restarts.
        if self._execution_mode() == "in_process":
            self._kick()
        queue = await asyncio.to_thread(self._queue_meta, admission.job_id)
        return SubmissionAck(
            id=admission.job_id,
            message=message,
            status="pending",
            queue=queue,
        )

    # -- durable reads -----------------------------------------------------

    async def get_view(self, job_id: str, principal: str | None) -> JobView | None:
        """Owner-checked durable status view (``None`` when not visible)."""
        owner = normalize_principal(principal)
        return await asyncio.to_thread(self._build_view, job_id, owner)

    def _build_view(self, job_id: str, owner: str) -> JobView | None:
        job = self._store.get_job(job_id, owner)
        if job is None:
            return None
        result = self._load_result(job)
        queue = self._queue_meta_sync(job)
        etag = self._etag(job, result)
        body = self._full_body(job, result, queue)
        summary = self._summary_body(job, result, queue)
        return JobView(
            job=job, result=result, queue=queue, etag=etag, body=body, summary=summary
        )

    def _load_result(self, job: job_store.JobRecord) -> dict | None:
        if not job.result_artifact_id:
            return None
        ref = self._store.get_artifact(job.result_artifact_id)
        if ref is None:
            return None
        cache_hit = bool((job.presentation or {}).get("_cache_hit"))
        started = time.perf_counter()
        fs_ref = _to_fs_ref(ref)
        try:
            if cache_hit and not self._artifacts.verify(fs_ref):
                self._invalidate_job_cache(job)
                return None
            reader = self._artifacts.open_read(fs_ref)
            with reader:
                raw = reader.read(32 * 1024 * 1024 + 1 if cache_hit else -1)
            if cache_hit and len(raw) > 32 * 1024 * 1024:
                self._invalidate_job_cache(job)
                return None
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001 - corrupt/missing result is a miss
            if cache_hit:
                self._invalidate_job_cache(job)
            logger.warning("result artifact %s unreadable", job.result_artifact_id)
            return None
        if not isinstance(parsed, dict):
            if cache_hit:
                self._invalidate_job_cache(job)
            return None
        parsed = dict(parsed)
        parsed["id"] = job.id
        if cache_hit:
            try:
                from ttml_fixer.services import cache_identity

                if not cache_identity.cache_eligibility(parsed):
                    self._invalidate_job_cache(job)
                    return None
            except Exception:  # noqa: BLE001 - cache trust is fail closed
                self._invalidate_job_cache(job)
                return None
            parsed["client_playback_offset_ms"] = _bounded_integer(
                (job.presentation or {}).get("client_playback_offset_ms", 0)
            )
            # Never report the original processing-stage timings as a new
            # execution; this is the current artifact read/verification cost.
            parsed["timings_ms"] = {
                "cache_lookup_ms": max(0, round((time.perf_counter() - started) * 1000))
            }
        return parsed

    def _lookup_verified_output(
        self,
        inputs: Mapping[str, Any],
        source_identity: Mapping[str, Any],
    ) -> tuple[job_store.CacheEntryRecord, job_store.ArtifactRef] | None:
        """Look up only after the exact input bytes have been read/verified."""
        request = inputs.get("cache_request")
        if not isinstance(request, Mapping) or request.get("cacheable") is not True:
            return None
        owner = request.get("owner")
        scope = request.get("scope")
        kind = request.get("kind")
        if kind not in {"search", "upload"} or not isinstance(owner, str) or not owner:
            return None
        if not isinstance(scope, str) or not scope:
            return None
        try:
            from ttml_fixer.services import cache_identity

            identity = cache_identity.verified_output_identity(
                kind=str(kind),
                owner=owner,
                scope=scope,
                source_identity=source_identity,
                recording_identity=request.get("recording_identity") or {},
                lyrics=inputs.get("lyrics") or None,
                sentences=inputs.get("sentences") or None,
                source_lines=request.get("source_lines") or [],
                lyrics_level=request.get("lyrics_level"),
                locale=request.get("locale"),
                pipeline=cache_identity.pipeline_identity(),
                shareable=bool(request.get("shareable")),
            )
        except Exception:  # noqa: BLE001 - identity failure disables reuse only
            return None
        if identity.get("cacheable") is not True:
            return None
        entry = self._store.get_cache_entry(
            scope=str(identity["scope"]), output_key=str(identity["key"])
        )
        if entry is None:
            return None
        try:
            stored_source = json.loads(entry.source_identity)
        except (TypeError, ValueError):
            stored_source = None
        if (
            entry.schema_fingerprint != identity["schema_fingerprint"]
            or entry.config_fingerprint != identity["config_fingerprint"]
            or entry.model_fingerprint != identity["model_fingerprint"]
            or stored_source != identity["source_identity"]
        ):
            self._store.invalidate_cache_entry(
                scope=entry.scope, output_key=entry.output_key, entry_id=entry.id
            )
            return None
        if self._read_cache_candidate(entry) is None:
            self._store.invalidate_cache_entry(
                scope=entry.scope, output_key=entry.output_key, entry_id=entry.id
            )
            return None
        ref = self._store.get_artifact(entry.artifact_id or "")
        if ref is None:
            self._store.invalidate_cache_entry(
                scope=entry.scope, output_key=entry.output_key, entry_id=entry.id
            )
            return None
        return entry, ref

    def _invalidate_job_cache(self, job: job_store.JobRecord) -> None:
        presentation = job.presentation or {}
        scope = presentation.get("_cache_scope")
        output_key = presentation.get("_cache_output_key")
        entry_id = presentation.get("_cache_entry_id")
        if isinstance(scope, str) and isinstance(output_key, str):
            try:
                self._store.invalidate_cache_entry(
                    scope=scope,
                    output_key=output_key,
                    entry_id=int(entry_id) if entry_id is not None else None,
                )
            except Exception:  # noqa: BLE001 - invalidation is best effort
                logger.warning("failed to invalidate corrupt cache metadata")

    def _etag(self, job: job_store.JobRecord, result: dict | None) -> str:
        stable_result = dict(result or {})
        if (job.presentation or {}).get("_cache_hit"):
            stable_result.pop("timings_ms", None)
        material = json.dumps(
            {
                "updated_at": job.updated_at,
                "internal_state": job.internal_state,
                "result": stable_result,
            },
            sort_keys=True,
            default=str,
        )
        return '"' + hashlib.sha256(material.encode("utf-8")).hexdigest()[:24] + '"'

    def _full_body(
        self, job: job_store.JobRecord, result: dict | None, queue: dict
    ) -> dict:
        source: dict = dict(result or {})
        presentation = job.presentation or {}
        body = {
            "id": job.id,
            "status": source.get("status") or job.status,
            "ttml_content": source.get("ttml_content"),
            "words": source.get("words") or [],
            "error": source.get("error") or job.error,
            "degraded": source.get("degraded") or [],
            "notes": source.get("notes") or [],
            "timings_ms": source.get("timings_ms") or {},
            "provenance": source.get("provenance") or {},
            "confidence": source.get("confidence") or {},
            "recording_identity": source.get("recording_identity") or {},
            # Playback offset is subscriber-specific (§4.2/R5.3).
            "client_playback_offset_ms": _bounded_integer(
                presentation.get("client_playback_offset_ms", 0)
            ),
            # Additive fields only below this line.
            "terminal_reason": job.terminal_reason,
            "queue": queue,
        }
        return body

    def _summary_body(
        self, job: job_store.JobRecord, result: dict | None, queue: dict
    ) -> dict:
        has_result = bool(result and result.get("ttml_content"))
        return {
            "id": job.id,
            "status": job.status,
            "terminal_reason": job.terminal_reason,
            "queue": queue,
            "has_result": has_result,
            "request_fingerprint": (job.presentation or {}).get("request_fingerprint"),
            "updated_at": job.updated_at,
        }

    # -- queue metadata (advisory only; never a completion promise) --------

    def _queue_meta(self, job_id: str) -> dict:
        return self._queue_meta_sync(self._store.get_job_any(job_id))

    def _queue_meta_simple(self, state: str) -> dict:
        return {
            "state": state,
            "jobs_ahead": 0,
            "age_s": 0.0,
            "worker_state": self._worker_state(),
            "eta_s": None,
        }

    def _queue_meta_sync(self, job: job_store.JobRecord | None) -> dict:
        if job is None:
            return self._queue_meta_simple("unknown")
        terminal = job.is_terminal
        work = self._store.get_work(job.work_id) if job.work_id else None
        jobs_ahead = 0 if terminal or not job.work_id else self._store.jobs_ahead(job.work_id)
        if terminal:
            end = job.finished_at or job.updated_at
        else:
            end = float(self._time())
        age_s = max(0.0, end - job.created_at)
        return {
            "state": job.internal_state,
            "jobs_ahead": jobs_ahead,
            "age_s": round(age_s, 3),
            "worker_state": self._worker_state(),
            # No real service history exists yet (§2/§4.3): ETA is unknown.
            "eta_s": None,
            "work_state": work.state if work is not None else None,
        }

    def _worker_state(self) -> str:
        if self._execution_mode() == "worker":
            from ttml_fixer import config

            state = config.read_worker_state()["state"]
            # Keep the legacy queue vocabulary (busy/idle/unknown); richer
            # worker detail is exposed through /health and /api/models/status.
            if state == "busy":
                return "busy"
            if state == "ready":
                return "idle"
            return "unknown"
        lock = self._store.worker_lock_status()
        if lock is None or not lock.is_live(float(self._time())):
            return "unknown"
        counts = self._store.counts().get("work_items", {})
        busy = int(counts.get("claimed", 0)) + int(counts.get("running", 0))
        return "busy" if busy else "idle"

    # -- execution (detached from requests) --------------------------------

    def _kick(self) -> None:
        """Ensure a dispatcher is draining the fair claim queue."""
        if self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._dispatcher is None or self._dispatcher.done():
            self._dispatcher = loop.create_task(
                self._dispatch_loop(), name="ttml-submission-dispatch"
            )

    async def _dispatch_loop(self) -> None:
        """Claim work in fair round-robin order and execute it."""
        while not self._closed:
            seq = self._admit_seq
            await self._sem.acquire()
            try:
                claim = await asyncio.to_thread(self._claim_next)
            except Exception:  # noqa: BLE001 - dispatcher must not die
                logger.exception("work claim failed")
                self._sem.release()
                return
            if claim is None:
                self._sem.release()
                # An admission raced our claim window: drain again.
                if self._admit_seq != seq:
                    continue
                return
            task = asyncio.create_task(
                self._run_claimed(claim), name="ttml-submission-exec"
            )
            self._exec_tasks.add(task)
            task.add_done_callback(self._exec_tasks.discard)

    def _claim_next(self) -> job_store.ClaimedWork | None:
        lock = self._store.acquire_worker_lock(self._worker_id)
        if lock is None:
            return None  # another worker owns execution (R4 handover)
        return self._store.claim_next(worker=self._worker_id)

    async def _run_claimed(self, claim: job_store.ClaimedWork) -> None:
        self._active += 1
        try:
            await self._execute(claim)
        finally:
            self._active -= 1
            self._sem.release()

    async def _execute(self, claim: job_store.ClaimedWork) -> None:
        work = claim.work
        fencing = claim.fencing_generation
        heartbeat = asyncio.create_task(
            self._heartbeat_loop(work.id, fencing),
            name="ttml-submission-heartbeat",
        )
        workdir: Any | None = None
        phase = "pending"
        try:
            inputs = dict(work.normalized_inputs or {})
            mode = str(inputs.get("mode") or "upload")
            if mode == "search":
                phase = "downloading"
                await asyncio.to_thread(
                    self._store.set_phase, work.id, fencing, "downloading"
                )
                file_bytes, workdir = await self._download(inputs)
            else:
                phase = "transcribing"
                await asyncio.to_thread(
                    self._store.set_phase, work.id, fencing, "transcribing"
                )
                file_bytes = await self._read_input(work)
            content_sha256 = hashlib.sha256(file_bytes).hexdigest()
            context_json = dict(inputs.get("context") or {})
            if mode == "search":
                source_identity = {
                    "provider": "youtube_music",
                    "content_sha256": content_sha256,
                    "recording_id": inputs.get("provider_recording_id") or None,
                    "spotify_uri": inputs.get("spotify_uri") or context_json.get("spotifyUri"),
                    "isrc": inputs.get("isrc") or context_json.get("isrc"),
                    "version_tags": list(
                        inputs.get("version_tags") or context_json.get("versionTags") or []
                    ),
                }
            else:
                source_identity = {
                    "provider": "upload",
                    "content_sha256": content_sha256,
                }
                if content_sha256 != inputs.get("content_sha256"):
                    source_identity = {}

            if source_identity:
                cache_hit = await asyncio.to_thread(
                    self._lookup_verified_output, inputs, source_identity
                )
                if cache_hit is not None:
                    entry, cached_artifact = cache_hit
                    await asyncio.to_thread(
                        self._store.begin_publish,
                        work.id,
                        fencing,
                        result_artifact=cached_artifact,
                    )
                    await asyncio.to_thread(
                        self._store.complete_work,
                        work.id,
                        fencing,
                        result_artifact=cached_artifact,
                        result_ref=f"artifact:{cached_artifact.id}",
                        cache_hit={
                            "scope": entry.scope,
                            "output_key": entry.output_key,
                            "entry_id": entry.id,
                        },
                    )
                    return

            phase = "transcribing"
            await asyncio.to_thread(
                self._store.set_phase, work.id, fencing, "transcribing"
            )
            context = self._rebuild_context(inputs)
            result = await call_pipeline_process_audio(
                file_bytes,
                inputs.get("lyrics") or None,
                inputs.get("sentences") or None,
                context=context,
            )
            result_dict = self._result_dict(result)
            result_dict.setdefault("id", work.id)
            await self._publish(
                work, fencing, result_dict, inputs, source_identity=source_identity
            )
        except asyncio.CancelledError:
            # API shutdown must not publish; durable state stays claimable
            # and restart recovery (R2 reconcile) re-queues it.
            raise
        except Exception as exc:  # noqa: BLE001 - terminal safe error stored
            logger.exception("submission work %s failed", work.id)
            await self._fail(
                work,
                fencing,
                exc,
                mode=locals().get("mode", "upload"),
                phase=phase,
            )
        finally:
            heartbeat.cancel()
            if workdir is not None:
                try:
                    await call_download_cleanup(workdir)
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    logger.warning("download cleanup failed for %s", work.id)

    async def _heartbeat_loop(self, work_id: str, fencing: int) -> None:
        ttl = float(self._store.lease_ttl_s)
        while True:
            await asyncio.sleep(max(1.0, ttl / 3.0))
            try:
                ok = await asyncio.to_thread(
                    self._store.heartbeat, work_id, self._worker_id, fencing
                )
            except Exception:  # noqa: BLE001
                return
            if not ok:
                return

    async def _download(self, inputs: Mapping[str, Any]) -> tuple[bytes, Any]:
        query = str(inputs.get("query") or "")
        duration = inputs.get("duration_ms")
        context_json = dict(inputs.get("context") or {})
        audio_path, _seconds = await call_download_and_verify(
            query,
            int(duration) if duration else None,
            expected_title=inputs.get("title"),
            expected_artists=list(inputs.get("artists") or []),
            expected_album=inputs.get("album"),
            expected_isrc=context_json.get("isrc"),
            expected_version_tags=list(inputs.get("version_tags") or []),
            spotify_uri=inputs.get("spotify_uri"),
        )
        file_bytes = await asyncio.to_thread(
            _read_path_bytes, audio_path
        )
        return file_bytes, getattr(audio_path, "parent", None)

    async def _read_input(self, work: job_store.WorkRecord) -> bytes:
        if not work.input_artifact_id:
            raise RuntimeError("upload work has no input artifact")
        ref = self._store.get_artifact(work.input_artifact_id)
        if ref is None:
            raise RuntimeError("input artifact missing")

        def _read() -> bytes:
            reader = self._artifacts.open_read(_to_fs_ref(ref))
            with reader:
                return reader.read()

        return await asyncio.to_thread(_read)

    def _rebuild_context(self, inputs: Mapping[str, Any]) -> Any | None:
        context_json = dict(inputs.get("context") or {})
        if not context_json:
            return None
        try:
            from ttml_fixer.models import TrackContext

            return TrackContext.model_validate(context_json)
        except Exception:  # noqa: BLE001 - context is optional metadata
            logger.warning("could not rebuild track context; continuing")
            return None

    @staticmethod
    def _result_dict(result: Any) -> dict:
        dump = getattr(result, "model_dump", None)
        if dump is not None:
            return dict(dump(mode="json"))
        return dict(result)

    async def _publish(
        self,
        work: job_store.WorkRecord,
        fencing: int,
        result_dict: dict,
        inputs: Mapping[str, Any],
        *,
        source_identity: Mapping[str, Any] | None = None,
    ) -> None:
        durable_result = dict(result_dict)
        # Playback compensation is subscriber presentation state, not part of
        # the shared result artifact or its cache identity.
        durable_result.pop("client_playback_offset_ms", None)
        payload = json.dumps(durable_result, ensure_ascii=False, sort_keys=True).encode(
            "utf-8"
        )
        cache_entry = self._build_cache_entry(inputs, result_dict, source_identity)

        def _commit() -> job_store.ArtifactRef:
            ref = self._artifacts.put_stream(io.BytesIO(payload))
            if cache_entry is not None and not self._artifacts.verify(_to_fs_ref(ref)):
                cache_metadata = None
            else:
                cache_metadata = cache_entry
            registered = self._store.register_artifact(_to_job_ref(ref))
            self._store.begin_publish(work.id, fencing, result_artifact=registered)
            self._store.complete_work(
                work.id,
                fencing,
                result_artifact=registered,
                result_ref=f"artifact:{registered.id}",
                cache_entry=cache_metadata,
            )
            return registered

        await asyncio.to_thread(_commit)
        await self._publish_compat_cache(result_dict, inputs)

    def _build_cache_entry(
        self,
        inputs: Mapping[str, Any],
        result_dict: Mapping[str, Any],
        source_identity: Mapping[str, Any] | None,
    ) -> dict | None:
        """Build durable cache metadata only from trusted worker/pipeline output."""
        request = inputs.get("cache_request")
        if (
            not isinstance(request, Mapping)
            or request.get("cacheable") is not True
            or not isinstance(source_identity, Mapping)
            or not request.get("scope")
        ):
            return None
        try:
            from ttml_fixer.services import cache_identity

            # Keep this path import-light: it can run under the offline guard
            # and never imports the model pipeline. Unknown auto-device state
            # conservatively disables reuse in this mode.
            pipeline_identity = cache_identity.pipeline_identity()
            identity = cache_identity.verified_output_identity(
                kind=str(request.get("kind") or inputs.get("mode") or ""),
                owner=str(request.get("owner") or ""),
                source_identity=source_identity,
                recording_identity=request.get("recording_identity") or {},
                lyrics=inputs.get("lyrics") or None,
                sentences=inputs.get("sentences") or None,
                source_lines=request.get("source_lines") or [],
                lyrics_level=request.get("lyrics_level"),
                locale=request.get("locale"),
                pipeline=pipeline_identity,
            )
            if (
                identity.get("cacheable") is not True
                or identity.get("scope") != request.get("scope")
                or not cache_identity.cache_eligibility(result_dict)
            ):
                return None
            return {
                "scope": identity["scope"],
                "output_key": identity["key"],
                "schema_fingerprint": identity["schema_fingerprint"],
                "config_fingerprint": identity["config_fingerprint"],
                "model_fingerprint": identity["model_fingerprint"],
                "source_identity": identity["source_identity"],
                "ttl_s": float(self._store.result_retention_s),
            }
        except Exception:  # noqa: BLE001 - cache errors never fail successful work
            logger.warning("could not build a trusted durable cache entry", exc_info=True)
            return None

    async def _publish_compat_cache(
        self, result_dict: dict, inputs: Mapping[str, Any]
    ) -> None:
        """Best-effort legacy file-cache/recording-index compatibility write."""
        recording_id = str(inputs.get("provider_recording_id") or "").strip()
        uri = str(inputs.get("spotify_uri") or "").strip()
        isrc = str(inputs.get("isrc") or "").strip()
        if not (recording_id or uri or isrc):
            return  # query-only identities are not cacheable (see pipeline)

        identity = {
            "provider_recording_id": recording_id or None,
            "spotify_uri": uri or None,
            "isrc": isrc or None,
            "version_tags": sorted(
                str(tag).casefold().strip()
                for tag in (inputs.get("version_tags") or [])
                if str(tag).strip()
            ),
        }
        settings = {"pipeline": 2, "submission_schema": 1}
        track = str(inputs.get("query") or inputs.get("title") or "")

        def _write() -> None:
            from ttml_fixer.services import result_cache

            key = result_cache.make_key(
                track,
                inputs.get("lyrics") or None,
                inputs.get("sentences") or None,
                settings,
                recording_identity=identity,
            )
            result_cache.put(key, result_dict)
            if recording_id:
                result_cache.index_recording(recording_id, key)

        try:
            await asyncio.to_thread(_write)
        except Exception:  # noqa: BLE001 - cache publication is best-effort
            logger.warning("compat result-cache publication failed")

    async def _fail(
        self,
        work: job_store.WorkRecord,
        fencing: int,
        exc: BaseException,
        *,
        mode: str,
        phase: str,
    ) -> None:
        # Only failures while the downloader is active get short transient
        # backoff/retry treatment; search pipeline failures are not downloads.
        retryable = mode == "search" and phase == "downloading"
        reason = "download_failed" if retryable else "processing_failed"

        def _fail_sync() -> None:
            self._store.fail_work(
                work.id,
                fencing,
                error=exc,
                terminal_reason=reason,
                retryable=retryable,
            )

        try:
            await asyncio.to_thread(_fail_sync)
        except job_store.StaleFencingError:
            logger.info("stale attempt for %s ignored", work.id)
        except Exception:  # noqa: BLE001
            logger.exception("could not persist failure for %s", work.id)

    # -- test/ops hooks ----------------------------------------------------

    async def quiesce(self, timeout: float = 30.0) -> None:
        """Wait until dispatching and executions are idle (tests/ops)."""
        deadline = time.monotonic() + timeout
        while True:
            dispatcher = self._dispatcher
            dispatcher_idle = dispatcher is None or dispatcher.done()
            if dispatcher_idle and self._active == 0 and not self._exec_tasks:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("submission service did not quiesce")
            await asyncio.sleep(0.01)


def _read_path_bytes(path: Any) -> bytes:
    from pathlib import Path

    return Path(path).read_bytes()


# ---------------------------------------------------------------------------
# Process-wide default service (production wiring; tests inject their own)
# ---------------------------------------------------------------------------

_default_service: SubmissionService | None = None


def get_service() -> SubmissionService:
    """The process-wide service built from resolved configuration."""
    global _default_service
    if _default_service is None:
        from ttml_fixer import config

        settings = config.settings()
        store = job_store.JobStore(settings.db_path)
        artifacts = artifact_store.ArtifactStore.from_settings(None, settings)
        _default_service = SubmissionService(
            store, artifacts, settings=settings
        )
    return _default_service


def set_service(service: SubmissionService | None) -> None:
    """Install a service instance (tests, custom wiring)."""
    global _default_service
    _default_service = service


def reset_service() -> None:
    """Drop the process-wide service (tests)."""
    set_service(None)


async def submit_upload(file_bytes: bytes, *args: Any, **kwargs: Any) -> SubmissionAck:
    """Module-level submission entry used by the HTTP routes (seam)."""
    return await get_service().submit_upload(file_bytes, *args, **kwargs)


async def submit_search(**kwargs: Any) -> SubmissionAck:
    """Module-level search submission entry used by the HTTP routes (seam)."""
    return await get_service().submit_search(**kwargs)
