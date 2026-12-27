"""Durable, single-host inference worker supervisor.

Run with ``python -m ttml_fixer.worker``.  The supervisor owns SQLite,
leases, heartbeat, disk/RSS checks, and atomic result publication.  It is
lightweight: all model/pipeline/provider imports occur in the spawn-created
inference child (``worker_runtime.inference_child_main``), after CPU thread
settings have been applied.

Execution is at-least-once.  The supervisor claims one work item at a time,
renews the work lease independently of native inference, and only publishes a
child-produced result artifact while the original fencing generation is
current.  IPC contains artifact references and bounded JSON metadata, never
waveforms or result bodies.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import multiprocessing
import os
import shutil
import signal
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import apply_startup_environment, resolve_settings
from .services import artifact_store, job_store
from .worker_runtime import (
    MAX_IPC_BYTES,
    PROTOCOL_VERSION,
    ChildProtocolError,
    decode_message,
    encode_message,
    inference_child_main,
)

logger = logging.getLogger("ttml_fixer.worker")

WORKER_STATE_SCHEMA_VERSION = 1
DEFAULT_POLL_INTERVAL_S = 0.5
DEFAULT_SHUTDOWN_GRACE_S = 30.0
DEFAULT_CHILD_STARTUP_TIMEOUT_S = 120.0
IPC_POLL_INTERVAL_S = 0.1
STATE_FILE_NAME = "worker-state.json"

_ERROR_MESSAGES = {
    "input_missing": "input artifact is missing or corrupt",
    "input_too_large": "input artifact exceeds the configured upload limit",
    "download_failed": "media download failed",
    "models_unavailable": "required models are unavailable",
    "processing_failed": "pipeline did not complete successfully",
    "invalid_result": "worker produced an invalid result",
    "result_too_large": "result exceeded the worker output bound",
    "artifact_storage_limit": "artifact storage safety limit reached",
    "worker_crashed": "inference child stopped unexpectedly",
    "worker_startup_failed": "inference child could not initialize",
    "processing_deadline_exceeded": "processing deadline exceeded",
    "worker_shutdown": "worker shutdown interrupted this attempt",
    "memory_safety_limit": "worker memory safety limit reached",
    "disk_safety_limit": "worker disk safety limit reached",
    "worker_protocol_error": "inference child protocol failure",
}


class WorkerError(RuntimeError):
    """Worker startup or execution failure."""


class WorkerSafetyError(WorkerError):
    """A required storage or memory safety signal is unavailable/unsafe."""


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _build_cache_entry(
    cache_request: Any,
    result_document: Mapping[str, Any],
    *,
    ttl_s: float,
) -> dict[str, Any] | None:
    """Create durable cache metadata only from verified worker output.

    The supervisor re-resolves the immutable model/configuration identity after
    child completion. A pre-download search request key is deliberately not
    published as a lookup alias; completed search identities include the
    actual content hash written by the child into result provenance.
    """
    if not isinstance(cache_request, Mapping) or cache_request.get("cacheable") is not True:
        return None
    kind = cache_request.get("kind")
    owner = cache_request.get("owner")
    scope = cache_request.get("scope")
    if kind not in {"search", "upload"} or not isinstance(owner, str) or not owner:
        return None
    if not isinstance(scope, str) or not scope:
        return None
    try:
        from .services import cache_identity

        if not cache_identity.cache_eligibility(result_document):
            return None
        provenance = result_document.get("provenance")
        source_identity = provenance.get("source_identity") if isinstance(provenance, Mapping) else None
        if not isinstance(source_identity, Mapping):
            return None
        if kind == "upload":
            requested_source = cache_request.get("source_identity")
            if (
                isinstance(requested_source, Mapping)
                and requested_source.get("content_sha256")
                != source_identity.get("content_sha256")
            ):
                return None
        pipeline = cache_identity.pipeline_identity()
        identity = cache_identity.verified_output_identity(
            kind=str(kind),
            owner=owner,
            scope=scope,
            source_identity=source_identity,
            recording_identity=cache_request.get("recording_identity") or {},
            lyrics=cache_request.get("lyrics") or None,
            sentences=cache_request.get("sentences") or None,
            source_lines=cache_request.get("source_lines") or [],
            lyrics_level=cache_request.get("lyrics_level"),
            locale=cache_request.get("locale"),
            pipeline=pipeline,
            shareable=bool(cache_request.get("shareable")),
        )
        if identity.get("cacheable") is not True or identity.get("scope") != scope:
            return None
        return {
            "scope": identity["scope"],
            "output_key": identity["key"],
            "schema_fingerprint": identity["schema_fingerprint"],
            "config_fingerprint": identity["config_fingerprint"],
            "model_fingerprint": identity["model_fingerprint"],
            "source_identity": identity["source_identity"],
            "ttl_s": float(ttl_s),
        }
    except Exception:  # noqa: BLE001 - optional caching never fails good work
        logger.warning("could not build verified worker cache metadata", exc_info=True)
        return None


def _message_for(code: str) -> str:
    return _ERROR_MESSAGES.get(code, "worker execution failed")


def _artifact_payload(ref: Any) -> dict[str, Any]:
    return {
        "id": str(ref.id),
        "path_token": str(ref.path_token),
        "sha256": str(ref.sha256),
        "size": int(ref.size),
        "kind": str(getattr(ref, "kind", "input")),
    }


def _fs_ref(raw: Any) -> artifact_store.ArtifactRef:
    return artifact_store.ArtifactRef(
        str(raw.id),
        str(raw.path_token),
        str(raw.sha256),
        int(raw.size),
        str(getattr(raw, "kind", "input")),
    )


def _read_rss_bytes(pid: int) -> int | None:
    """Best-effort instantaneous RSS reader for Linux, Windows and macOS."""
    if pid <= 0:
        return None
    proc_statm = Path(f"/proc/{pid}/statm")
    try:
        fields = proc_statm.read_text(encoding="ascii").split()
        if len(fields) >= 2:
            page_size = getattr(os, "sysconf", lambda _name: 4096)("SC_PAGE_SIZE")
            return int(fields[1]) * int(page_size)
    except (OSError, ValueError, AttributeError):
        pass

    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
            kernel32.CloseHandle.restype = wintypes.BOOL
            psapi.GetProcessMemoryInfo.argtypes = (
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            )
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            access = 0x0400 | 0x0010  # PROCESS_QUERY_INFORMATION | VM_READ
            handle = kernel32.OpenProcess(access, False, pid)
            if not handle:
                return None
            try:
                counters = _ProcessMemoryCounters()
                counters.cb = ctypes.sizeof(counters)
                if psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb
                ):
                    return int(counters.WorkingSetSize)
            finally:
                kernel32.CloseHandle(handle)
        except (AttributeError, OSError, TypeError, ValueError):
            return None

    # psutil is optional.  It is not a backend dependency, but when installed
    # it provides the most accurate cross-platform instantaneous process RSS.
    try:
        import psutil  # type: ignore[import-not-found]

        return int(psutil.Process(pid).memory_info().rss)
    except Exception:
        return None


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically replace a private worker state document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


class WorkerSupervisor:
    """One active job and one reusable spawn-safe inference child.

    The optional injected store/artifact store/settings and clocks are
    primarily for deterministic offline tests.  Production callers normally
    create the supervisor through :func:`run_worker`.
    """

    def __init__(
        self,
        settings: Any | None = None,
        *,
        store: Any | None = None,
        artifacts: Any | None = None,
        worker_id: str | None = None,
        mock_mode: bool | None = None,
        processor_spec: str | None = None,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        shutdown_grace_s: float = DEFAULT_SHUTDOWN_GRACE_S,
        child_startup_timeout_s: float = DEFAULT_CHILD_STARTUP_TIMEOUT_S,
        heartbeat_interval_s: float | None = None,
        stop_event: threading.Event | None = None,
        rss_reader: Callable[[int], int | None] | None = None,
        clock: Callable[[], float] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings or resolve_settings()
        self.worker_id = worker_id or f"worker-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        self._owns_store = store is None
        self.store = store or job_store.JobStore(self.settings.db_path)
        self._owns_artifacts = artifacts is None
        self.artifacts = artifacts or artifact_store.ArtifactStore.from_settings(
            None, self.settings, grace_s=self.settings.artifact_sweep_grace_s
        )
        self.mock_mode = (
            _env_bool("TTML_FIXER_MOCK_MODELS", False)
            if mock_mode is None
            else bool(mock_mode)
        )
        self.processor_spec = processor_spec
        self.poll_interval_s = max(0.02, float(poll_interval_s))
        self.shutdown_grace_s = max(0.0, float(shutdown_grace_s))
        self.child_startup_timeout_s = max(0.1, float(child_startup_timeout_s))
        ttl_interval = min(
            float(self.store.lease_ttl_s), float(self.store.worker_lock_ttl_s)
        ) / 3.0
        self.heartbeat_interval_s = max(
            0.05,
            min(ttl_interval, 10.0)
            if heartbeat_interval_s is None
            else float(heartbeat_interval_s),
        )
        self.stop_event = stop_event or threading.Event()
        self._clock = clock or time.time
        self._monotonic = monotonic or time.monotonic
        self._rss_reader = rss_reader or _read_rss_bytes
        self._state_path = Path(self.settings.state_dir) / STATE_FILE_NAME
        self._context = multiprocessing.get_context("spawn")
        self._child: Any | None = None
        self._child_start_count = 0
        self._child_restart_count = 0
        self._connection: Any | None = None
        self._active: job_store.ClaimedWork | None = None
        self._lock_acquired = False
        self._lock_lost = False
        self._claim_lost = False
        self._closed = False
        self._last_state: dict[str, Any] = {}
        self._exit_state: str | None = None
        self._exit_error_code: str | None = None
        self._startup_error_code: str | None = None
        self._startup_safety_code: str | None = None
        self._last_reconcile = 0.0
        self._last_heartbeat = 0.0
        # Separate from the heartbeat: the state document is written just before
        # each heartbeat check, and sharing its timer kept the lock from ever
        # being renewed.
        self._last_state_write = 0.0
        self._last_safety_check = 0.0
        self._last_memory: int | None = None
        self._last_disk_free: int | None = None
        self._memory_safe = False
        self._disk_safe = False
        if int(getattr(self.settings, "inference_workers", 1)) != 1:
            raise WorkerError("worker runtime currently supports exactly one inference child")

    # -- external control -------------------------------------------------

    def request_shutdown(self) -> None:
        """Ask the supervisor to stop claiming and finish within grace."""
        self.stop_event.set()

    @property
    def child_pid(self) -> int | None:
        return self._child.pid if self._child is not None else None

    @property
    def active_work_id(self) -> str | None:
        return self._active.work_id if self._active is not None else None

    # -- lifecycle --------------------------------------------------------

    def run(self, *, once: bool = False) -> int:
        """Acquire ownership, recover stale state, then process bounded work."""
        acquired = False
        exit_code = 0
        try:
            if getattr(self.settings, "execution_mode", "worker") != "worker":
                logger.error(
                    "standalone worker requires TTML_FIXER_EXECUTION_MODE=worker"
                )
                return 2
            # Ensure OpenMP/BLAS environment exists before a child can import
            # native libraries.  The parent itself remains model-stack-free.
            apply_startup_environment()
            lock = self.store.acquire_worker_lock(self.worker_id)
            if lock is None:
                logger.error("another live inference worker owns this state database")
                return 2
            acquired = self._lock_acquired = True
            self._last_heartbeat = self._monotonic()
            self._write_state("starting")
            self._reconcile()
            while not self.stop_event.is_set():
                safety = self._refresh_safety()
                self._write_state("ready")
                if not safety:
                    logger.error("worker memory/disk safety check failed; refusing new work")
                    code = self._unsafe_code()
                    self._exit_state, self._exit_error_code = "unsafe", code
                    self._write_state("unsafe", last_error_code=code)
                    exit_code = 3
                    break
                try:
                    claim = self.store.claim_next(worker=self.worker_id)
                except Exception:
                    logger.exception("durable work claim failed")
                    self._exit_state, self._exit_error_code = "error", "claim_failed"
                    self._write_state("error", last_error_code="claim_failed")
                    exit_code = 1
                    break
                if claim is not None:
                    self._claim_lost = False
                    self._active = claim
                    self._write_state("busy", active_work_id=claim.work_id, force=True)
                    try:
                        outcome = self._run_claim(claim)
                    except Exception:
                        logger.exception("unhandled worker execution error for %s", claim.work_id)
                        self._stop_child(force=True)
                        if not self._lock_lost:
                            self._fail(claim, "worker_crashed", retryable=True)
                        outcome = "failed"
                    finally:
                        self._active = None
                    if self._lock_lost:
                        exit_code = 2
                        break
                    if outcome == "waiting_models":
                        exit_code = 0
                        break
                    if outcome == "fatal":
                        exit_code = 3 if self._exit_state == "unsafe" else 1
                        break
                    if once:
                        break
                    continue
                if once:
                    break
                if not self._heartbeat():
                    self._lock_lost = True
                    exit_code = 2
                    break
                now = self._monotonic()
                if now - self._last_reconcile >= 30.0:
                    self._reconcile()
                    self._last_reconcile = now
                self.stop_event.wait(self.poll_interval_s)
            if self.stop_event.is_set():
                self._write_state("stopped", force=True)
        except KeyboardInterrupt:
            self.request_shutdown()
            self._write_state("stopped", force=True)
        except Exception:
            logger.exception("worker supervisor failed")
            self._exit_state, self._exit_error_code = "error", "worker_supervisor_failed"
            self._write_state("error", last_error_code="worker_supervisor_failed")
            exit_code = 1
        finally:
            if self._active is not None:
                self._interrupt_active_for_shutdown(self._active)
            child_stopped = self._stop_child(force=False)
            if acquired and child_stopped and not self._lock_lost:
                final_state = self._exit_state or "stopped"
                self._write_state(
                    final_state,
                    active_work_id=None,
                    last_error_code=self._exit_error_code,
                    force=True,
                )
                with contextlib.suppress(Exception):
                    self.store.release_worker_lock(self.worker_id)
            self._close()
        return exit_code

    def _close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_store:
            with contextlib.suppress(Exception):
                self.store.close()

    def _reconcile(self) -> None:
        def verify(ref: Any) -> bool:
            try:
                return self.artifacts.verify(_fs_ref(ref))
            except Exception:
                return False

        try:
            report = self.store.reconcile(verify_artifact=verify)
            if report.total:
                logger.info("worker startup/recovery reconciliation: %s", report)
        except Exception:
            # A failed DB reconciliation is a hard worker startup issue: do
            # not claim around inconsistent leases/publications.
            raise
        self._last_reconcile = self._monotonic()

    # -- safeguards and state ---------------------------------------------

    def _refresh_safety(self, *, force: bool = False) -> bool:
        now = self._monotonic()
        if not force and now - self._last_safety_check < 1.0:
            return self._memory_safe and self._disk_safe
        self._last_safety_check = now
        pids = [os.getpid()]
        if self._child is not None and self._child.is_alive() and self._child.pid:
            pids.append(int(self._child.pid))
        rss_values = [self._rss_reader(pid) for pid in pids]
        memory = None if any(value is None for value in rss_values) else sum(
            int(value) for value in rss_values if value is not None
        )
        self._last_memory = memory
        ceiling = int(self.settings.worker_memory_max_bytes)
        self._memory_safe = memory is not None and memory <= ceiling

        try:
            usage_roots = {
                Path(self.settings.state_dir),
                Path(self.artifacts.root),
                Path(tempfile.gettempdir()),
            }
            free = min(shutil.disk_usage(root).free for root in usage_roots)
            spool_bytes = int(self.artifacts.stats().bytes)
            spool_limit = int(self.settings.spool_max_bytes)
            reserve = int(self.settings.disk_reserve_bytes)
            self._last_disk_free = int(free)
            self._disk_safe = free >= reserve and spool_bytes <= spool_limit
        except (OSError, AttributeError, TypeError, ValueError):
            self._last_disk_free = None
            self._disk_safe = False
        return self._memory_safe and self._disk_safe

    def _unsafe_code(self) -> str:
        if not self._memory_safe:
            return "memory_safety_limit"
        return "disk_safety_limit"

    def _write_state(
        self,
        state: str,
        *,
        active_work_id: str | None = None,
        last_error_code: str | None = None,
        force: bool = False,
    ) -> None:
        from . import metrics

        now = self._monotonic()
        if not force and self._last_state.get("state") == state and now - self._last_state_write < self.heartbeat_interval_s:
            return
        if active_work_id is None and self._active is not None and state == "busy":
            active_work_id = self._active.work_id
        value = {
            "schema_version": WORKER_STATE_SCHEMA_VERSION,
            "state": state,
            "heartbeat_at": float(self._clock()),
            "worker_id": self.worker_id,
            "active_work_id": active_work_id,
            "memory_rss_bytes": self._last_memory,
            "memory_safe": bool(self._memory_safe),
            "disk_free_bytes": self._last_disk_free,
            "disk_safe": bool(self._disk_safe),
            "last_error_code": last_error_code,
            "mode": "mock" if self.mock_mode else "production",
            "child_restart_count": self._child_restart_count,
            "stage_durations": metrics.snapshot()["histograms"],
        }
        try:
            _atomic_json(self._state_path, value)
            self._last_state = value
            self._last_state_write = now
        except OSError:
            # Durable processing must not be allowed to die because a
            # best-effort health document could not be refreshed.
            logger.exception("could not update worker state document")

    # -- lock/lease heartbeats --------------------------------------------

    def _heartbeat(self, active: job_store.ClaimedWork | None = None) -> bool:
        now = self._monotonic()
        if now - self._last_heartbeat < self.heartbeat_interval_s:
            return True
        try:
            if not self.store.heartbeat_worker_lock(self.worker_id):
                self._lock_lost = True
                return False
            if active is not None and not self.store.heartbeat(
                active.work_id, self.worker_id, active.fencing_generation
            ):
                self._claim_lost = True
                return False
        except Exception:
            logger.exception("worker lease heartbeat failed; ownership is uncertain")
            self._lock_lost = True
            return False
        self._last_heartbeat = now
        self._refresh_safety()
        self._write_state("busy" if active is not None else "ready", force=True)
        return True

    # -- child lifecycle / IPC --------------------------------------------

    def _child_options(self) -> dict[str, Any]:
        return {
            "spool_root": str(self.artifacts.root),
            "spool_max_bytes": int(self.settings.spool_max_bytes),
            "disk_reserve_bytes": int(self.settings.disk_reserve_bytes),
            "max_audio_bytes": int(self.settings.max_upload_bytes),
            "mock_mode": self.mock_mode,
        }

    def _start_child(self, active: job_store.ClaimedWork | None = None) -> bool:
        if self._child is not None and self._child.is_alive() and self._connection is not None:
            return True
        self._startup_error_code = None
        self._startup_safety_code = None
        self._stop_child(force=True)
        if self._child_start_count > 0:
            self._child_restart_count += 1
        self._child_start_count += 1
        parent, child = self._context.Pipe(duplex=True)
        proc = self._context.Process(
            target=inference_child_main,
            args=(child, self._child_options(), self.processor_spec),
            name=f"ttml-inference-{self.worker_id[-8:]}",
            daemon=False,
        )
        proc.start()
        child.close()
        self._child = proc
        self._connection = parent
        deadline = self._monotonic() + self.child_startup_timeout_s
        while self._monotonic() < deadline:
            if parent.poll(IPC_POLL_INTERVAL_S):
                try:
                    message = decode_message(parent.recv_bytes(MAX_IPC_BYTES))
                except (EOFError, OSError, ChildProtocolError):
                    break
                if message.get("type") == "ready" and message.get("protocol") == PROTOCOL_VERSION:
                    if not self._refresh_safety(force=True):
                        self._startup_safety_code = self._unsafe_code()
                        self._exit_state, self._exit_error_code = "unsafe", self._startup_safety_code
                        self._write_state("unsafe", active_work_id=active.work_id if active else None,
                                          last_error_code=self._startup_safety_code, force=True)
                        break
                    self._write_state("busy" if active else "ready", active_work_id=active.work_id if active else None, force=True)
                    return True
                if message.get("type") == "startup_error":
                    code = str(message.get("error_code") or "worker_startup_failed")
                    if code not in _ERROR_MESSAGES:
                        code = "worker_startup_failed"
                    self._startup_error_code = code
                    state = "waiting_for_models" if code == "models_unavailable" else "error"
                    self._exit_state, self._exit_error_code = state, code
                    self._write_state(state, active_work_id=active.work_id if active else None,
                                      last_error_code=code, force=True)
                    break
            if not proc.is_alive():
                break
            if active is not None and not self._heartbeat(active):
                break
            if active is not None and active.work.started_at is not None:
                processing_deadline = float(active.work.started_at) + float(self.settings.processing_deadline_s)
                if self._clock() >= processing_deadline:
                    break
            if not self._refresh_safety():
                self._startup_safety_code = self._unsafe_code()
                self._exit_state, self._exit_error_code = "unsafe", self._startup_safety_code
                self._write_state("unsafe", active_work_id=active.work_id if active else None,
                                  last_error_code=self._startup_safety_code, force=True)
                break
        self._stop_child(force=True)
        return False

    def _stop_child(self, *, force: bool) -> bool:
        proc = self._child
        conn = self._connection
        if proc is None:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()
            self._connection = None
            return True
        if proc.is_alive() and not force and conn is not None:
            with contextlib.suppress(Exception):
                conn.send_bytes(encode_message({"type": "stop"}, limit=16 * 1024))
            proc.join(timeout=min(2.0, max(0.1, self.shutdown_grace_s)))
        if proc.is_alive():
            with contextlib.suppress(Exception):
                proc.terminate()
            proc.join(timeout=2.0)
        if proc.is_alive():
            kill = getattr(proc, "kill", None)
            if callable(kill):
                with contextlib.suppress(Exception):
                    kill()
            proc.join(timeout=2.0)
        stopped = not proc.is_alive()
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
        if stopped:
            with contextlib.suppress(Exception):
                proc.close()
            self._child = None
            self._connection = None
        return stopped

    # -- work execution ---------------------------------------------------

    def _build_command(self, claim: job_store.ClaimedWork) -> dict[str, Any]:
        work = claim.work
        metadata = dict(work.normalized_inputs or {})
        raw_cache_request = metadata.pop("cache_request", None)
        cache_request = None
        mode = metadata.get("mode", "upload")
        if (
            isinstance(raw_cache_request, Mapping)
            and raw_cache_request.get("kind") in {"search", "upload"}
            and raw_cache_request.get("kind") == mode
            and isinstance(raw_cache_request.get("owner"), str)
            and isinstance(raw_cache_request.get("scope"), str)
            and isinstance(raw_cache_request.get("recording_identity"), Mapping)
        ):
            cache_request = {
                "kind": raw_cache_request.get("kind"),
                "owner": raw_cache_request["owner"],
                "scope": raw_cache_request["scope"],
                "recording_identity": dict(raw_cache_request["recording_identity"]),
            }
        ref = None
        if metadata.get("mode", "upload") == "upload":
            if not work.input_artifact_id:
                raise WorkerError("upload work has no input artifact")
            stored = self.store.get_artifact(work.input_artifact_id)
            if stored is None:
                raise WorkerError("input artifact is missing")
            if int(stored.size) > int(self.settings.max_upload_bytes):
                raise WorkerError("input artifact is too large")
            ref = _artifact_payload(stored)
        command = {
            "protocol": PROTOCOL_VERSION,
            "type": "run",
            "work_id": work.id,
            "fencing_generation": claim.fencing_generation,
            "attempt": int(work.attempts),
            "metadata": metadata,
            "cache_request": cache_request,
            "input_artifact": ref,
        }
        encode_message(command)
        return command

    def _run_claim(self, claim: job_store.ClaimedWork) -> str:
        """Run one claim, renewing its lease while the child is busy."""
        try:
            if not self._start_child(active=claim):
                if self._lock_lost or self._claim_lost:
                    return "stale"
                if self._startup_safety_code is not None:
                    self._fail(claim, self._startup_safety_code, retryable=False)
                    return "fatal"
                if self._startup_error_code == "models_unavailable":
                    self._fail(claim, "models_unavailable", retryable=False)
                    return "waiting_models"
                if self._startup_error_code is not None:
                    self._fail(claim, "worker_startup_failed", retryable=False)
                    return "fatal"
                if claim.work.started_at is not None and self._clock() >= (
                    float(claim.work.started_at) + float(self.settings.processing_deadline_s)
                ):
                    self._fail(claim, "processing_deadline_exceeded", retryable=False)
                elif self.stop_event.is_set():
                    self._fail(claim, "worker_shutdown", retryable=True)
                else:
                    self._fail(claim, "worker_startup_failed", retryable=True)
                return "failed"
            command = self._build_command(claim)
            if self._connection is None or self._child is None:
                self._fail(claim, "worker_crashed", retryable=True)
                return "failed"
            self._connection.send_bytes(encode_message(command))
        except (ChildProtocolError, WorkerError, OSError, EOFError) as exc:
            logger.warning("worker rejected work %s (%s)", claim.work_id, type(exc).__name__)
            if not self._lock_lost:
                text = str(exc).lower()
                code = "input_too_large" if "too large" in text else (
                    "input_missing" if "input" in text else "worker_protocol_error"
                )
                self._fail(claim, code, retryable=False)
            return "failed"

        start = self._monotonic()
        deadline_s = float(self.settings.processing_deadline_s)
        started_at = claim.work.started_at
        elapsed_before_claim = max(0.0, self._clock() - float(started_at)) if started_at is not None else 0.0
        deadline = start + max(0.0, deadline_s - elapsed_before_claim)
        shutdown_deadline: float | None = None
        next_heartbeat = start + self.heartbeat_interval_s
        while True:
            if self.stop_event.is_set() and shutdown_deadline is None:
                shutdown_deadline = self._monotonic() + self.shutdown_grace_s
            if self._monotonic() >= deadline:
                self._stop_child(force=True)
                if not self._lock_lost:
                    self._fail(claim, "processing_deadline_exceeded", retryable=False)
                return "failed"
            if shutdown_deadline is not None and self._monotonic() >= shutdown_deadline:
                self._stop_child(force=True)
                if not self._lock_lost:
                    self._fail(claim, "worker_shutdown", retryable=True)
                return "interrupted"
            if self._child is None or not self._child.is_alive():
                self._stop_child(force=True)
                if not self._lock_lost:
                    self._fail(claim, "worker_crashed", retryable=True)
                return "crashed"
            if self._connection is not None and self._connection.poll(IPC_POLL_INTERVAL_S):
                try:
                    message = decode_message(self._connection.recv_bytes(MAX_IPC_BYTES))
                except (EOFError, OSError, ChildProtocolError):
                    self._stop_child(force=True)
                    if not self._lock_lost:
                        self._fail(claim, "worker_protocol_error", retryable=True)
                    return "crashed"
                kind = message.get("type")
                if message.get("work_id") not in (None, claim.work_id):
                    self._stop_child(force=True)
                    self._fail(claim, "worker_protocol_error", retryable=False)
                    return "failed"
                if message.get("fencing_generation") not in (None, claim.fencing_generation):
                    self._stop_child(force=True)
                    self._fail(claim, "worker_protocol_error", retryable=False)
                    return "failed"
                if kind == "cache_probe":
                    artifact = None
                    try:
                        artifact = self._resolve_cache_probe(claim, message)
                    except Exception:  # noqa: BLE001 - cache failures are ordinary misses
                        logger.warning(
                            "cache probe failed for work %s; continuing uncached",
                            claim.work_id,
                            exc_info=True,
                        )
                    response: dict[str, Any] = {
                        "type": "cache_decision",
                        "hit": artifact is not None,
                    }
                    if artifact is not None:
                        response["artifact"] = artifact
                    try:
                        self._connection.send_bytes(
                            encode_message(response, limit=16 * 1024)
                        )
                    except (OSError, EOFError, ChildProtocolError):
                        self._stop_child(force=True)
                        self._fail(claim, "worker_protocol_error", retryable=False)
                        return "failed"
                    continue
                if kind == "phase":
                    phase = message.get("phase")
                    if phase not in {"downloading", "transcribing", "aligning", "formatting"}:
                        self._stop_child(force=True)
                        self._fail(claim, "worker_protocol_error", retryable=False)
                        return "failed"
                    try:
                        self.store.set_phase(claim.work_id, claim.fencing_generation, phase)
                    except job_store.StaleFencingError:
                        self._claim_lost = True
                        self._stop_child(force=True)
                        return "stale"
                    except Exception:
                        self._stop_child(force=True)
                        self._fail(claim, "worker_protocol_error", retryable=False)
                        return "failed"
                    continue
                if kind == "error":
                    code = str(message.get("error_code") or "processing_failed")
                    if code not in _ERROR_MESSAGES:
                        code = "processing_failed"
                    retryable = bool(message.get("retryable"))
                    if code == "models_unavailable":
                        self._exit_state, self._exit_error_code = "waiting_for_models", code
                        self._write_state("waiting_for_models", active_work_id=claim.work_id,
                                          last_error_code=code, force=True)
                        self._fail(claim, code, retryable=False)
                        return "waiting_models"
                    self._fail(claim, code, retryable=retryable)
                    return "failed"
                if kind == "result":
                    return self._publish(claim, message)
                if kind == "startup_error":
                    code = str(message.get("error_code") or "worker_startup_failed")
                    if code not in _ERROR_MESSAGES:
                        code = "worker_startup_failed"
                    state = "waiting_for_models" if code == "models_unavailable" else "error"
                    self._exit_state, self._exit_error_code = state, code
                    self._write_state(state, active_work_id=claim.work_id,
                                      last_error_code=code, force=True)
                    self._fail(claim, code, retryable=False)
                    return "waiting_models" if code == "models_unavailable" else "fatal"
                self._stop_child(force=True)
                self._fail(claim, "worker_protocol_error", retryable=False)
                return "failed"

            now = self._monotonic()
            if now >= next_heartbeat:
                if not self._heartbeat(claim):
                    self._stop_child(force=True)
                    return "stale"
                next_heartbeat = now + self.heartbeat_interval_s
            if not self._refresh_safety():
                code = self._unsafe_code()
                self._exit_state, self._exit_error_code = "unsafe", code
                self._write_state("unsafe", active_work_id=claim.work_id,
                                  last_error_code=code, force=True)
                self._stop_child(force=True)
                if not self._lock_lost:
                    self._fail(claim, code, retryable=False)
                return "fatal"

    def _resolve_cache_probe(
        self,
        claim: job_store.ClaimedWork,
        message: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """Resolve an exact post-download cache key before model inference."""
        metadata = claim.work.normalized_inputs or {}
        cache_request = metadata.get("cache_request") if isinstance(metadata, Mapping) else None
        source_identity = message.get("source_identity")
        if (
            not isinstance(cache_request, Mapping)
            or cache_request.get("cacheable") is not True
            or not isinstance(source_identity, Mapping)
        ):
            return None
        kind = cache_request.get("kind")
        owner = cache_request.get("owner")
        scope = cache_request.get("scope")
        if kind not in {"upload", "search"} or not isinstance(owner, str) or not owner:
            return None
        if not isinstance(scope, str) or not scope:
            return None
        try:
            from .services import cache_identity

            identity = cache_identity.verified_output_identity(
                kind=str(kind),
                owner=owner,
                scope=scope,
                source_identity=source_identity,
                recording_identity=cache_request.get("recording_identity") or {},
                lyrics=metadata.get("lyrics") or None,
                sentences=metadata.get("sentences") or None,
                source_lines=cache_request.get("source_lines") or [],
                lyrics_level=cache_request.get("lyrics_level"),
                locale=cache_request.get("locale"),
                pipeline=cache_identity.pipeline_identity(),
                shareable=bool(cache_request.get("shareable")),
            )
        except Exception:  # noqa: BLE001 - unresolved identity means miss
            return None
        if identity.get("cacheable") is not True:
            return None
        for field in (
            "scope", "key", "schema_fingerprint", "config_fingerprint",
            "model_fingerprint",
        ):
            message_field = "output_key" if field == "key" else field
            if message.get(message_field) != identity.get(field):
                return None
        if kind == "upload":
            requested_source = cache_request.get("source_identity")
            if (
                isinstance(requested_source, Mapping)
                and requested_source.get("content_sha256")
                != identity["source_identity"].get("content_sha256")
            ):
                return None
        entry = self.store.get_cache_entry(
            scope=str(identity["scope"]), output_key=str(identity["key"])
        )
        if entry is None:
            return None
        if (
            entry.schema_fingerprint != identity["schema_fingerprint"]
            or entry.config_fingerprint != identity["config_fingerprint"]
            or entry.model_fingerprint != identity["model_fingerprint"]
        ):
            return None
        try:
            stored_identity = json.loads(entry.source_identity)
        except (TypeError, ValueError):
            stored_identity = None
        if stored_identity != identity["source_identity"] or not entry.artifact_id:
            return None
        ref = self.store.get_artifact(entry.artifact_id)
        if (
            ref is None
            or ref.sha256 != entry.checksum
            or int(ref.size) != int(entry.size_bytes)
        ):
            self.store.invalidate_cache_entry(
                scope=entry.scope, output_key=entry.output_key, entry_id=entry.id
            )
            return None
        fs_ref = _fs_ref(ref)
        try:
            if not self.artifacts.verify(fs_ref):
                raise WorkerSafetyError("cache artifact checksum mismatch")
            with self.artifacts.open_read(fs_ref) as reader:
                raw = reader.read(32 * 1024 * 1024 + 1)
            if len(raw) > 32 * 1024 * 1024:
                raise WorkerSafetyError("cache result exceeds worker result bound")
            result = json.loads(raw.decode("utf-8"))
            if not isinstance(result, Mapping) or not cache_identity.cache_eligibility(result):
                raise WorkerSafetyError("cache result is not trusted acoustic output")
            provenance = result.get("provenance")
            stored_source = provenance.get("source_identity") if isinstance(provenance, Mapping) else None
            if not isinstance(stored_source, Mapping) or stored_source.get("content_sha256") != identity["source_identity"].get("content_sha256"):
                raise WorkerSafetyError("cache result source identity mismatch")
        except Exception:  # noqa: BLE001 - corrupt entries are misses and invalidated
            self.store.invalidate_cache_entry(
                scope=entry.scope, output_key=entry.output_key, entry_id=entry.id
            )
            return None
        return _artifact_payload(ref)

    def _publish(self, claim: job_store.ClaimedWork, message: dict[str, Any]) -> str:
        raw_ref = message.get("artifact")
        if not isinstance(raw_ref, dict):
            self._fail(claim, "worker_protocol_error", retryable=False)
            return "failed"
        try:
            ref = artifact_store.ArtifactRef(
                str(raw_ref["id"]),
                str(raw_ref["path_token"]),
                str(raw_ref["sha256"]),
                int(raw_ref["size"]),
                str(raw_ref.get("kind") or "result"),
            )
            if ref.size < 0 or ref.size > 32 * 1024 * 1024 or not self.artifacts.verify(ref):
                raise WorkerSafetyError("result artifact failed size/checksum verification")
            cache_entry = None
            try:
                with self.artifacts.open_read(ref) as reader:
                    result_bytes = reader.read(32 * 1024 * 1024 + 1)
                if len(result_bytes) <= 32 * 1024 * 1024:
                    result_document = json.loads(result_bytes.decode("utf-8"))
                    if isinstance(result_document, Mapping):
                        from . import metrics

                        timings = result_document.get("timings_ms")
                        if isinstance(timings, Mapping):
                            for stage, duration_ms in timings.items():
                                if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool):
                                    metrics.observe_stage(str(stage), float(duration_ms) / 1000.0)
                        if not self.mock_mode and not str(ref.kind).startswith("mock"):
                            metadata = claim.work.normalized_inputs or {}
                            cache_request = (
                                metadata.get("cache_request")
                                if isinstance(metadata, Mapping)
                                else None
                            )
                            cache_entry = _build_cache_entry(
                                cache_request,
                                result_document,
                                ttl_s=float(self.store.result_retention_s),
                            )
            except Exception:  # noqa: BLE001 - optional metrics/cache parsing never blocks publication
                logger.warning(
                    "worker result metadata unavailable for work %s",
                    claim.work_id,
                )
            registered = self.store.register_artifact(
                (ref.id, ref.path_token, ref.sha256, ref.size, ref.kind)
            )
            self.store.begin_publish(
                claim.work_id,
                claim.fencing_generation,
                result_artifact=registered,
            )
            result_ref = f"{'mock-artifact' if self.mock_mode else 'artifact'}:{ref.id}"
            cache_hit = (
                {
                    "scope": cache_entry["scope"],
                    "output_key": cache_entry["output_key"],
                }
                if message.get("cache_hit") is True and cache_entry is not None
                else None
            )
            self.store.complete_work(
                claim.work_id,
                claim.fencing_generation,
                result_artifact=registered,
                result_ref=result_ref,
                cache_entry=cache_entry,
                cache_hit=cache_hit,
            )
            logger.info("published work %s to durable artifact", claim.work_id)
            return "completed"
        except job_store.StaleFencingError:
            logger.info("stale work attempt %s result ignored", claim.work_id)
            self._claim_lost = True
            return "stale"
        except Exception:
            logger.exception("result publication failed for work %s", claim.work_id)
            if not self._lock_lost:
                self._fail(claim, "artifact_storage_limit", retryable=True)
            return "failed"

    def _fail(self, claim: job_store.ClaimedWork, code: str, *, retryable: bool) -> None:
        try:
            self.store.fail_work(
                claim.work_id,
                claim.fencing_generation,
                error=_message_for(code),
                terminal_reason=code,
                retryable=retryable,
            )
        except job_store.StaleFencingError:
            logger.info("stale work failure for %s ignored", claim.work_id)
        except Exception:
            logger.exception("could not persist failure for work %s", claim.work_id)

    def _interrupt_active_for_shutdown(self, claim: job_store.ClaimedWork) -> None:
        self._stop_child(force=True)
        if not self._lock_lost:
            self._fail(claim, "worker_shutdown", retryable=True)


def run_worker(
    *,
    once: bool = False,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    shutdown_grace_s: float = DEFAULT_SHUTDOWN_GRACE_S,
) -> int:
    """Resolve production settings and run the worker service."""
    apply_startup_environment()
    worker = WorkerSupervisor(
        resolve_settings(),
        poll_interval_s=poll_interval_s,
        shutdown_grace_s=shutdown_grace_s,
    )
    previous: dict[int, Any] = {}

    def request_stop(signum: int, _frame: Any) -> None:
        logger.info("received shutdown signal %s", signum)
        worker.request_shutdown()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError, OSError):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, request_stop)
    try:
        return worker.run(once=once)
    finally:
        for sig, handler in previous.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, handler)


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ttml_fixer.worker",
        description="Run the single-host durable TTML inference worker.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="claim and process at most one work item, then exit",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL_S,
        help="seconds between idle queue checks (default: %(default)s)",
    )
    parser.add_argument(
        "--shutdown-grace",
        type=float,
        default=DEFAULT_SHUTDOWN_GRACE_S,
        help="seconds to finish active work after a shutdown signal (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if args.poll_interval <= 0 or args.shutdown_grace < 0:
        parser.error("poll interval must be positive and shutdown grace non-negative")
    logging.basicConfig(
        level=os.environ.get("TTML_FIXER_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return run_worker(
        once=args.once,
        poll_interval_s=args.poll_interval,
        shutdown_grace_s=args.shutdown_grace,
    )


__all__ = [
    "DEFAULT_POLL_INTERVAL_S",
    "DEFAULT_SHUTDOWN_GRACE_S",
    "STATE_FILE_NAME",
    "WorkerError",
    "WorkerSafetyError",
    "WorkerSupervisor",
    "_read_rss_bytes",
    "run_worker",
]


if __name__ == "__main__":  # pragma: no cover - subprocess CLI
    raise SystemExit(_cli())
