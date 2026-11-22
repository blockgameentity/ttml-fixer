"""Named deployment profiles and validated effective configuration.

This module is the single place where the backend's *deployment profile* and
its resource limits are resolved.  It is deliberately dependency-free (Python
standard library only) so it can run before any native library (torch, OpenMP
backends, NumPy) is imported, and so ``python -m ttml_fixer.config`` can print
an effective-configuration report on any host.

Profiles
--------

``TTML_FIXER_PROFILE`` selects a named profile (case-insensitive):

===================  =======================================================
``default``          The historical GPU-era behavior.  Nothing is changed:
                     no thread-pool environment is exported and all legacy
                     defaults apply.  (Alias: ``legacy``.)
``homelab-cpu``      The conservative CPU profile from the project roadmap
                     for the shared homelab host (i5-10600KF, 48 GiB, CPU
                     only): torch intra/inter-op threads 4/1, OMP/MKL
                     threads 4, OpenBLAS/NumExpr threads 1, device ``cpu``,
                     dtype ``fp32``, ``torch.compile`` off, model preload
                     off, batch item count 1, 2 transfer workers, 1 decode
                     worker, and the queue/memory/storage caps below.
                     (Aliases: ``homelab``, ``homelab_cpu``, ``cpu-homelab``.)
===================  =======================================================

Selecting the profile is **opt-in**: with ``TTML_FIXER_PROFILE`` unset the
``default`` profile preserves the existing GPU-deployment behavior exactly.
An unknown profile name is rejected with :class:`ConfigError`.

Resolution and validation
-------------------------

Every setting resolves in a fixed, deterministic order:

1. its canonical ``TTML_FIXER_*`` environment variable,
2. its documented aliases (including pre-existing environment names whose
   semantics still match, e.g. ``TTML_FIXER_DOWNLOAD_CONCURRENCY`` for
   ``transfer_workers``),
3. the value of the selected profile.

Validation is deterministic: values that cannot be parsed at all are
**rejected** with :class:`ConfigError`; values that parse but fall outside the
documented bounds are **clamped** into range and the clamp is recorded in
``Settings.clamps``.  Thread settings are additionally clamped to the
available CPU budget (cgroup quota, CPU affinity, and ``os.cpu_count()``,
overridable with ``TTML_FIXER_CPU_BUDGET`` for containers/tests), and the
worker memory ceiling is reduced when the detected/cgroup memory is lower.

New configuration names
-----------------------

==============================  ==================  ==========================
Environment variable            Default profile     ``homelab-cpu``
==============================  ==================  ==========================
``TTML_FIXER_PROFILE``           ``default``          (selector)
``TTML_FIXER_TORCH_INTRAOP_THREADS`` (alias ``TTML_FIXER_CPU_THREADS``)  4
``TTML_FIXER_TORCH_INTEROP_THREADS``                          1
``TTML_FIXER_OMP_THREADS`` (alias ``OMP_NUM_THREADS``)        4
``TTML_FIXER_MKL_THREADS`` (alias ``MKL_NUM_THREADS``)        4
``TTML_FIXER_OPENBLAS_THREADS`` (alias ``OPENBLAS_NUM_THREADS``)  1
``TTML_FIXER_NUMEXPR_THREADS`` (alias ``NUMEXPR_NUM_THREADS``)   1
``TTML_FIXER_MODEL_DEVICE``      ``auto``             ``cpu``
``TTML_FIXER_MODEL_DTYPE``       ``fp16``             ``fp32``
``TTML_FIXER_BATCH_ITEM_COUNT``  8                    1
``TTML_FIXER_TRANSFER_WORKERS`` (alias ``TTML_FIXER_DOWNLOAD_CONCURRENCY``)  4 / 2
``TTML_FIXER_DECODE_WORKERS``    4                    1
``TTML_FIXER_API_PROCESSES``     1                    1
``TTML_FIXER_INFERENCE_WORKERS`` 1                    1
``TTML_FIXER_MAX_CONCURRENT_JOBS``  2                 1
``TTML_FIXER_MAX_QUEUED_WORK``   100                  100
``TTML_FIXER_MAX_ACTIVE_PER_PRINCIPAL``  3            3
``TTML_FIXER_MAX_SUBSCRIBERS``   1000                 1000
``TTML_FIXER_MAX_UPLOAD_BYTES``  64 MiB               64 MiB
``TTML_FIXER_MAX_DECODED_SECONDS``  900               900
``TTML_FIXER_QUEUE_WAIT_DEADLINE_S``  86400           86400
``TTML_FIXER_PROCESSING_DEADLINE_S``  7200            7200
``TTML_FIXER_SPOOL_MAX_BYTES``   8 GiB                8 GiB
``TTML_FIXER_RESULT_CACHE_MAX_BYTES``  2 GiB          2 GiB
``TTML_FIXER_DISK_RESERVE_BYTES``  5 GiB              5 GiB
``TTML_FIXER_WORKER_MEMORY_MAX_BYTES``  32 GiB        32 GiB
``TTML_FIXER_JOB_RETENTION_S``   604800               604800
``TTML_FIXER_RESULT_RETENTION_S``  2592000            2592000
``TTML_FIXER_STATE_DIR``        ``~/.cache/ttml-fixer/state`` (both profiles)
``TTML_FIXER_DB_PATH``          ``<state_dir>/jobs.sqlite3`` (derived)
``TTML_FIXER_SPOOL_DIR``        ``<state_dir>/spool`` (derived)
``TTML_FIXER_LEASE_TTL_S``      120                  120
``TTML_FIXER_WORK_MAX_ATTEMPTS`` 2                    2
``TTML_FIXER_WORKER_LOCK_TTL_S`` 300                  300
``TTML_FIXER_ARTIFACT_SWEEP_GRACE_S`` 3600            3600
``TTML_FIXER_CACHE_ENTRY_COUNT_CAP`` 200              200
``TTML_FIXER_EXECUTION_MODE``   ``in_process``       ``in_process``
``worker-state.json``           ``<state_dir>/worker-state.json``
==============================  ==================  ==========================

``TTML_FIXER_STATE_DIR`` is the durable-state root (SQLite database, spool,
and the worker-owned ``worker-state.json`` heartbeat). ``TTML_FIXER_EXECUTION_MODE``
selects ``in_process`` (legacy default: the API runs the pipeline) or
``worker`` (the API only persists/adopts work; run the separate
``python -m ttml_fixer.worker`` service). Worker mode imports no model stack
and does not wait for worker/model startup. A missing or stale worker
heartbeat is reported offline/unknown but does not prevent durable queue
admission; a fresh explicit unsafe-memory/disk report does. Mode values are
validated and never silently fall back. ``TTML_FIXER_DB_PATH`` /
``TTML_FIXER_SPOOL_DIR`` default to the
named files/directories under the resolved ``state_dir``: when only
``TTML_FIXER_STATE_DIR`` is set, the derived paths follow it (the source is
reported as ``derived from state_dir``).  ``TTML_FIXER_LEASE_TTL_S`` bounds
work-item execution leases, ``TTML_FIXER_WORKER_LOCK_TTL_S`` the single-host
worker ownership lock, ``TTML_FIXER_WORK_MAX_ATTEMPTS`` the bounded retry
per work item (2 execution attempts),
``TTML_FIXER_ARTIFACT_SWEEP_GRACE_S`` the grace period before unreferenced
artifacts are reclaimed, and ``TTML_FIXER_CACHE_ENTRY_COUNT_CAP`` the
result-cache entry count cap (byte caps use
``TTML_FIXER_RESULT_CACHE_MAX_BYTES``).

``TTML_FIXER_DEMUCS_BATCH``, ``TTML_FIXER_CTC_BATCH`` and
``TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS`` keep their existing names and legacy
default of 8; ``TTML_FIXER_BATCH_ITEM_COUNT`` acts as their shared fallback
and the ``homelab-cpu`` profile sets all of them to 1.

Startup hooks
-------------

* :func:`apply_startup_environment` - call **once at process start before any
  native import** (``ttml_fixer.main`` does this first).  It exports the
  thread-pool variables (``OMP_NUM_THREADS`` etc.) and bridges resolved
  profile values to the legacy environment names read by existing services.
  In the ``default`` profile with nothing explicitly configured it changes
  nothing.
* :func:`worker_startup` - the single worker-startup hook that applies the
  torch intra/inter-op thread limits.  It is idempotent and must never be
  called per job: torch thread settings are process-global and must be set
  once, before any torch work.

Diagnostics
-----------

``python -m ttml_fixer.config`` (or :func:`diagnostics`) prints the effective
configuration as JSON.  Secret-looking values (cookie files, browser cookie
sources, tokens) are redacted, and the report distinguishes the *requested*
device/configuration from the *initialized worker state* (for example the
torch thread counts actually applied at worker startup).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ConfigError",
    "EXECUTION_IN_PROCESS",
    "EXECUTION_MODES",
    "EXECUTION_WORKER",
    "PROFILE_DEFAULT",
    "PROFILE_HOMELAB_CPU",
    "SETTING_SPECS",
    "Settings",
    "WORKER_OFFLINE_STATE",
    "WORKER_STATE_FILENAME",
    "WORKER_STATES",
    "WORKER_STATE_SCHEMA_VERSION",
    "WORKER_STATE_STALE_AFTER_S",
    "apply_startup_environment",
    "combine_cpu_signals",
    "detect_cpu_budget",
    "detect_memory_limit",
    "diagnostics",
    "initialized_worker_state",
    "parse_cgroup_memory_limit",
    "parse_cgroup_v1_cpu_quota",
    "parse_cgroup_v2_cpu_max",
    "reset_worker_state",
    "resolve_profile",
    "resolve_settings",
    "resolve_state_paths",
    "read_worker_state",
    "settings",
    "worker_state_path",
    "worker_memory_ceiling",
    "worker_startup",
]


class ConfigError(ValueError):
    """Raised when a configuration value is invalid and cannot be clamped."""


# ---------------------------------------------------------------------------
# Units and profile names
# ---------------------------------------------------------------------------

KiB = 1024
MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024

ENV_PROFILE = "TTML_FIXER_PROFILE"
#: Explicit CPU-budget override for containers and deterministic tests.
ENV_CPU_BUDGET = "TTML_FIXER_CPU_BUDGET"

PROFILE_DEFAULT = "default"
PROFILE_HOMELAB_CPU = "homelab-cpu"

#: Execution modes (roadmap R4): who claims and runs durable work.
EXECUTION_IN_PROCESS = "in_process"
EXECUTION_WORKER = "worker"
EXECUTION_MODES: tuple[str, ...] = (EXECUTION_IN_PROCESS, EXECUTION_WORKER)

#: Worker heartbeat file under the resolved state dir (R4 persisted state).
WORKER_STATE_FILENAME = "worker-state.json"

#: States a worker may persist in its state file (schema version 1).
WORKER_STATES = frozenset(
    {"starting", "ready", "busy", "waiting_for_models", "unsafe", "stopped", "error"}
)
#: State reported when no fresh worker heartbeat exists.
WORKER_OFFLINE_STATE = "offline"

#: Spellings accepted from worker writers and normalised to the canonical
#: schema states above (the writer should emit the canonical forms; the
#: reader stays tolerant so an older worker build cannot wedge the API).
_WORKER_STATE_ALIASES = {
    "idle": "ready",
    "waiting-for-models": "waiting_for_models",
    "waiting_for_models": "waiting_for_models",
    "resource-limited": "unsafe",
    "resource_limited": "unsafe",
    "ownership-lost": "error",
    "ownership_lost": "error",
    "stopping": "stopped",
}

#: Version for the worker-owned persisted health heartbeat.  A heartbeat is
#: stale once it is older than the configured ``worker_lock_ttl_s`` (the
#: agreed R4 freshness bound); this constant is only the fallback tolerance
#: used when settings cannot be resolved.
WORKER_STATE_SCHEMA_VERSION = 1
WORKER_STATE_STALE_AFTER_S = 30.0

_PROFILE_ALIASES = {
    "default": PROFILE_DEFAULT,
    "legacy": PROFILE_DEFAULT,
    "homelab-cpu": PROFILE_HOMELAB_CPU,
    "homelab": PROFILE_HOMELAB_CPU,
    "homelab_cpu": PROFILE_HOMELAB_CPU,
    "cpu-homelab": PROFILE_HOMELAB_CPU,
}


def resolve_profile(env: Mapping[str, str] | None = None) -> str:
    """Return the selected profile name, rejecting unknown values."""
    env = os.environ if env is None else env
    raw = env.get(ENV_PROFILE)
    if raw is None or not raw.strip():
        return PROFILE_DEFAULT
    key = raw.strip().lower()
    if key not in _PROFILE_ALIASES:
        raise ConfigError(
            f"{ENV_PROFILE}={raw!r} is not a known profile "
            f"(expected one of: {sorted(set(_PROFILE_ALIASES))})"
        )
    return _PROFILE_ALIASES[key]


# ---------------------------------------------------------------------------
# Setting table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setting:
    """One validated deployment setting."""

    name: str
    env: str
    kind: str  # "int" | "bool" | "enum" (bytes are plain integers)
    default: Any  # value under the ``default`` profile
    homelab: Any  # value under the ``homelab-cpu`` profile
    aliases: tuple[str, ...] = ()
    lo: int | None = None
    hi: int | None = None
    choices: tuple[str, ...] = ()
    #: Thread settings are additionally clamped to the detected CPU budget.
    thread: bool = False


SETTING_SPECS: tuple[Setting, ...] = (
    # --- CPU thread model (roadmap §2: torch 4/1, OMP/MKL 4, BLAS/NumExpr 1) --
    Setting("torch_intraop_threads", "TTML_FIXER_TORCH_INTRAOP_THREADS", "int", 4, 4,
            aliases=("TTML_FIXER_CPU_THREADS",), lo=1, thread=True),
    Setting("torch_interop_threads", "TTML_FIXER_TORCH_INTEROP_THREADS", "int", 1, 1,
            lo=1, thread=True),
    Setting("omp_threads", "TTML_FIXER_OMP_THREADS", "int", 4, 4,
            aliases=("OMP_NUM_THREADS",), lo=1, thread=True),
    Setting("mkl_threads", "TTML_FIXER_MKL_THREADS", "int", 4, 4,
            aliases=("MKL_NUM_THREADS",), lo=1, thread=True),
    Setting("openblas_threads", "TTML_FIXER_OPENBLAS_THREADS", "int", 1, 1,
            aliases=("OPENBLAS_NUM_THREADS",), lo=1, thread=True),
    Setting("numexpr_threads", "TTML_FIXER_NUMEXPR_THREADS", "int", 1, 1,
            aliases=("NUMEXPR_NUM_THREADS",), lo=1, thread=True),
    # --- Device / precision (CPU / fp32 in the homelab profile) --------------
    Setting("model_device", "TTML_FIXER_MODEL_DEVICE", "enum", "auto", "cpu",
            choices=("auto", "cuda", "cpu")),
    # ``TTML_FIXER_DEMUCS_FP32`` is the legacy boolean spelling of the dtype.
    Setting("model_dtype", "TTML_FIXER_MODEL_DTYPE", "enum", "fp16", "fp32",
            aliases=("TTML_FIXER_DEMUCS_FP32",), choices=("fp32", "fp16", "bf16")),
    Setting("torch_compile", "TTML_FIXER_TORCH_COMPILE", "bool", True, False),
    Setting("model_preload", "TTML_FIXER_PRELOAD_MODELS", "bool", True, False),
    Setting("keep_models_loaded", "TTML_FIXER_KEEP_MODELS_LOADED", "bool", True, True),
    # --- Batching (roadmap §2: one item per batch on CPU) --------------------
    Setting("batch_item_count", "TTML_FIXER_BATCH_ITEM_COUNT", "int", 8, 1,
            lo=1, hi=64),
    Setting("demucs_batch", "TTML_FIXER_DEMUCS_BATCH", "int", 8, 1,
            aliases=("TTML_FIXER_BATCH_ITEM_COUNT",), lo=1, hi=64),
    Setting("ctc_batch", "TTML_FIXER_CTC_BATCH", "int", 8, 1,
            aliases=("TTML_FIXER_BATCH_ITEM_COUNT",), lo=1, hi=64),
    Setting("aligner_batch_segments", "TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS", "int", 8, 1,
            aliases=("TTML_FIXER_BATCH_ITEM_COUNT",), lo=1, hi=64),
    # --- I/O and job concurrency -------------------------------------------
    Setting("transfer_workers", "TTML_FIXER_TRANSFER_WORKERS", "int", 4, 2,
            aliases=("TTML_FIXER_DOWNLOAD_CONCURRENCY",), lo=1, hi=16),
    Setting("decode_workers", "TTML_FIXER_DECODE_WORKERS", "int", 4, 1,
            lo=1, hi=16),
    Setting("api_processes", "TTML_FIXER_API_PROCESSES", "int", 1, 1,
            lo=1, hi=4),
    Setting("inference_workers", "TTML_FIXER_INFERENCE_WORKERS", "int", 1, 1,
            lo=1, hi=4),
    Setting("max_concurrent_jobs", "TTML_FIXER_MAX_CONCURRENT_JOBS", "int", 2, 1,
            lo=1, hi=16),
    # --- Admission caps (roadmap §2) ---------------------------------------
    Setting("max_queued_work", "TTML_FIXER_MAX_QUEUED_WORK", "int", 100, 100,
            lo=1, hi=10000),
    Setting("max_active_per_principal", "TTML_FIXER_MAX_ACTIVE_PER_PRINCIPAL", "int", 3, 3,
            lo=1, hi=1000),
    Setting("max_subscribers", "TTML_FIXER_MAX_SUBSCRIBERS", "int", 1000, 1000,
            lo=1, hi=1000000),
    Setting("max_upload_bytes", "TTML_FIXER_MAX_UPLOAD_BYTES", "bytes", 64 * MiB, 64 * MiB,
            lo=1 * MiB, hi=1 * GiB),
    Setting("max_decoded_seconds", "TTML_FIXER_MAX_DECODED_SECONDS", "int", 900, 900,
            lo=1, hi=86400),
    Setting("queue_wait_deadline_s", "TTML_FIXER_QUEUE_WAIT_DEADLINE_S", "int", 86400, 86400,
            lo=1, hi=2592000),
    Setting("processing_deadline_s", "TTML_FIXER_PROCESSING_DEADLINE_S", "int", 7200, 7200,
            lo=1, hi=2592000),
    # --- Storage and memory caps ------------------------------------------
    Setting("spool_max_bytes", "TTML_FIXER_SPOOL_MAX_BYTES", "bytes", 8 * GiB, 8 * GiB,
            lo=1 * MiB, hi=1024 * GiB),
    Setting("result_cache_max_bytes", "TTML_FIXER_RESULT_CACHE_MAX_BYTES", "bytes", 2 * GiB, 2 * GiB,
            lo=1 * MiB, hi=1024 * GiB),
    Setting("disk_reserve_bytes", "TTML_FIXER_DISK_RESERVE_BYTES", "bytes", 5 * GiB, 5 * GiB,
            lo=0, hi=1024 * GiB),
    Setting("worker_memory_max_bytes", "TTML_FIXER_WORKER_MEMORY_MAX_BYTES", "bytes", 32 * GiB, 32 * GiB,
            lo=1 * MiB, hi=4096 * GiB),
    Setting("job_retention_s", "TTML_FIXER_JOB_RETENTION_S", "int", 604800, 604800,
            lo=1, hi=7776000),
    Setting("result_retention_s", "TTML_FIXER_RESULT_RETENTION_S", "int", 2592000, 2592000,
            lo=1, hi=31536000),
    # --- Durable job store (roadmap §4.1) ----------------------------------
    Setting("state_dir", "TTML_FIXER_STATE_DIR", "path",
            "~/.cache/ttml-fixer/state", "~/.cache/ttml-fixer/state"),
    Setting("db_path", "TTML_FIXER_DB_PATH", "path",
            "~/.cache/ttml-fixer/state/jobs.sqlite3", "~/.cache/ttml-fixer/state/jobs.sqlite3"),
    Setting("spool_dir", "TTML_FIXER_SPOOL_DIR", "path",
            "~/.cache/ttml-fixer/state/spool", "~/.cache/ttml-fixer/state/spool"),
    Setting("lease_ttl_s", "TTML_FIXER_LEASE_TTL_S", "int", 120, 120,
            lo=5, hi=86400),
    Setting("work_max_attempts", "TTML_FIXER_WORK_MAX_ATTEMPTS", "int", 2, 2,
            lo=1, hi=10),
    Setting("worker_lock_ttl_s", "TTML_FIXER_WORKER_LOCK_TTL_S", "int", 300, 300,
            lo=5, hi=86400),
    Setting("artifact_sweep_grace_s", "TTML_FIXER_ARTIFACT_SWEEP_GRACE_S", "int", 3600, 3600,
            lo=0, hi=2592000),
    Setting("cache_entry_count_cap", "TTML_FIXER_CACHE_ENTRY_COUNT_CAP", "int", 200, 200,
            lo=1, hi=1000000),
    # --- API / worker isolation ------------------------------------------
    Setting("execution_mode", "TTML_FIXER_EXECUTION_MODE", "enum",
            EXECUTION_IN_PROCESS, EXECUTION_IN_PROCESS, choices=EXECUTION_MODES),
)

#: Path settings derived from ``state_dir`` when that setting is explicitly
#: configured but the concrete path is not (reported as
#: ``derived from state_dir``).
_STATE_DERIVED_PATHS: dict[str, str] = {
    "db_path": "jobs.sqlite3",
    "spool_dir": "spool",
}

_SPECS_BY_NAME = {s.name: s for s in SETTING_SPECS}


# ---------------------------------------------------------------------------
# Value parsing (deterministic reject for garbage)
# ---------------------------------------------------------------------------

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _parse_int(raw: Any, label: str) -> int:
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        raise ConfigError(f"{label}: {raw!r} is not an integer") from None


def _parse_bool(raw: Any, label: str) -> bool:
    value = str(raw).strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ConfigError(f"{label}: {raw!r} is not a boolean (use true/false)")


def _parse_enum(raw: Any, label: str, choices: Sequence[str]) -> str:
    value = str(raw).strip().lower()
    if value not in choices:
        raise ConfigError(f"{label}: {raw!r} is not one of {sorted(choices)}")
    return value


def _parse_path(raw: Any, label: str) -> str:
    """A non-empty filesystem path string (``~`` expanded at resolution).

    ``~`` expansion is best-effort: a service process with a minimal
    environment (no ``HOME``/``USERPROFILE``) must not crash at startup, so
    an unexpandable ``~`` keeps its literal value.
    """
    value = str(raw).strip()
    if not value:
        raise ConfigError(f"{label}: path value must not be empty")
    try:
        return str(Path(value).expanduser())
    except (RuntimeError, OSError):
        return str(Path(value))


# ---------------------------------------------------------------------------
# Host allowance detection (cgroup aware, fully simulated in tests)
# ---------------------------------------------------------------------------


def parse_cgroup_v2_cpu_max(text: str) -> int | None:
    """CPU budget from a cgroup-v2 ``cpu.max`` body (``quota period``)."""
    parts = text.strip().split()
    if len(parts) != 2:
        return None
    quota_raw, period_raw = parts
    if quota_raw == "max":
        return None
    try:
        quota, period = int(quota_raw), int(period_raw)
    except ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, quota // period)


def parse_cgroup_v1_cpu_quota(quota_text: str, period_text: str) -> int | None:
    """CPU budget from cgroup-v1 ``cpu.cfs_quota_us``/``cpu.cfs_period_us``."""
    try:
        quota, period = int(quota_text.strip()), int(period_text.strip())
    except (TypeError, ValueError):
        return None
    if quota <= 0 or period <= 0:
        return None
    return max(1, quota // period)


def parse_cgroup_memory_limit(text: str) -> int | None:
    """Memory ceiling from ``memory.max`` / ``memory.limit_in_bytes`` text.

    ``max`` and the cgroup-v1 "unlimited" sentinel both mean "no limit", and a
    cgroup quota can never exceed the real machine's memory, so values at or
    above 2**60 are treated as "not limited".
    """
    value = text.strip()
    if not value or value == "max":
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    if parsed <= 0 or parsed >= 2**60:
        return None
    return parsed


def combine_cpu_signals(
    override: int | None,
    cgroup_v2: int | None,
    cgroup_v1: int | None,
    affinity: int | None,
    cpu_count: int | None,
) -> int:
    """Combine CPU-allowance signals; the tightest one wins (min 1)."""
    signals = [s for s in (override, cgroup_v2, cgroup_v1, affinity, cpu_count) if s]
    return max(1, min(signals)) if signals else 1


def _default_reader(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


def detect_cpu_budget(
    env: Mapping[str, str] | None = None,
    *,
    reader: Callable[[str], str | None] | None = None,
) -> int:
    """Available CPU budget: override < cgroup quota < affinity < cpu_count."""
    env = os.environ if env is None else env
    override: int | None = None
    raw = env.get(ENV_CPU_BUDGET)
    if raw is not None and raw.strip():
        override = _parse_int(raw, ENV_CPU_BUDGET)
        if override < 1:
            raise ConfigError(f"{ENV_CPU_BUDGET} must be >= 1 (got {raw!r})")
    reader = _default_reader if reader is None else reader
    v2 = parse_cgroup_v2_cpu_max(reader("/sys/fs/cgroup/cpu.max") or "")
    v1 = parse_cgroup_v1_cpu_quota(
        reader("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") or "",
        reader("/sys/fs/cgroup/cpu/cpu.cfs_period_us") or "",
    )
    affinity: int | None = None
    with contextlib.suppress(AttributeError, OSError):
        affinity = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    return combine_cpu_signals(override, v2, v1, affinity, os.cpu_count())


def detect_memory_limit(
    env: Mapping[str, str] | None = None,
    *,
    reader: Callable[[str], str | None] | None = None,
) -> int | None:
    """Cgroup memory ceiling in bytes, or ``None`` when no limit is visible."""
    env = os.environ if env is None else env  # reserved for future overrides
    reader = _default_reader if reader is None else reader
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        found = parse_cgroup_memory_limit(reader(path) or "")
        if found is not None:
            return found
    return None


#: Memory left for the OS/API/other services on a full host (roadmap §2).
MEMORY_HEADROOM_BYTES = 8 * GiB


def worker_memory_ceiling(
    configured: int, detected: int | None, headroom: int = MEMORY_HEADROOM_BYTES
) -> int:
    """Effective worker memory ceiling for the actual host allowance.

    The configured ceiling (32 GiB in the homelab profile) is reduced when the
    detected/cgroup memory is lower, keeping up to ``headroom`` for the OS and
    friends but never less than half of a small allowance.
    """
    if detected is None:
        return configured
    reserved = min(headroom, detected // 2)
    return max(1, min(configured, detected - reserved))


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """Effective configuration: resolved values plus their provenance."""

    profile: str
    values: Mapping[str, Any]
    requested: Mapping[str, Any]
    sources: Mapping[str, str]
    clamps: tuple[str, ...]
    cpu_budget: int
    memory_limit_bytes: int | None

    def __getattr__(self, item: str) -> Any:
        try:
            return self.__dict__["values"][item]
        except KeyError:
            raise AttributeError(item) from None

    def as_dict(self) -> dict[str, Any]:
        return dict(self.values)


#: ``Setting`` value -> environment names that legacy readers still consume.
#: :func:`apply_startup_environment` bridges resolved values to these names.
ENV_EXPORTS: dict[str, tuple[str, ...]] = {
    "omp_threads": ("OMP_NUM_THREADS",),
    "mkl_threads": ("MKL_NUM_THREADS",),
    "openblas_threads": ("OPENBLAS_NUM_THREADS",),
    "numexpr_threads": ("NUMEXPR_NUM_THREADS",),
    "model_device": ("TTML_FIXER_MODEL_DEVICE",),
    # Legacy boolean spelling of the dtype ("fp32" -> true).
    "model_dtype": ("TTML_FIXER_DEMUCS_FP32",),
    "torch_compile": ("TTML_FIXER_TORCH_COMPILE",),
    "model_preload": ("TTML_FIXER_PRELOAD_MODELS",),
    "keep_models_loaded": ("TTML_FIXER_KEEP_MODELS_LOADED",),
    "demucs_batch": ("TTML_FIXER_DEMUCS_BATCH",),
    "ctc_batch": ("TTML_FIXER_CTC_BATCH",),
    "aligner_batch_segments": ("TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS",),
    "transfer_workers": ("TTML_FIXER_DOWNLOAD_CONCURRENCY",),
    "decode_workers": ("TTML_FIXER_DECODE_WORKERS",),
    "max_concurrent_jobs": ("TTML_FIXER_MAX_CONCURRENT_JOBS",),
}


def _lookup(spec: Setting, env: Mapping[str, str]) -> tuple[str | None, str]:
    """First non-empty value among canonical env, aliases; else ``(None, ...)``."""
    candidates = (spec.env,) + spec.aliases
    for name in candidates:
        raw = env.get(name)
        if raw is not None and str(raw).strip():
            return str(raw), name
    return None, "profile default"


def _profile_value(spec: Setting, profile: str) -> Any:
    return spec.homelab if profile == PROFILE_HOMELAB_CPU else spec.default


def resolve_settings(
    env: Mapping[str, str] | None = None,
    *,
    cpu_budget: int | None = None,
    memory_limit: int | None = None,
) -> Settings:
    """Resolve every setting for ``env`` with deterministic validation.

    ``cpu_budget`` / ``memory_limit`` may be supplied to simulate a smaller
    container or host allowance (used by tests); otherwise they are detected.
    """
    env = os.environ if env is None else env
    profile = resolve_profile(env)
    budget = detect_cpu_budget(env) if cpu_budget is None else max(1, cpu_budget)
    mem_limit = detect_memory_limit(env) if memory_limit is None else memory_limit

    values: dict[str, Any] = {}
    requested: dict[str, Any] = {}
    sources: dict[str, str] = {}
    clamps: list[str] = []

    for spec in SETTING_SPECS:
        raw, source = _lookup(spec, env)
        if raw is None:
            value = _profile_value(spec, profile)
            sources[spec.name] = source
        elif spec.name == "model_dtype" and source == "TTML_FIXER_DEMUCS_FP32":
            # The legacy DEMUCS_FP32 alias is a boolean spelling of the dtype.
            value = "fp32" if _parse_bool(raw, source) else "fp16"
            sources[spec.name] = source
        elif spec.kind == "bool":
            value = _parse_bool(raw, source)
            sources[spec.name] = source
        elif spec.kind == "enum":
            value = _parse_enum(raw, source, spec.choices)
            sources[spec.name] = source
        elif spec.kind == "path":
            value = _parse_path(raw, source)
            sources[spec.name] = source
        else:
            value = _parse_int(raw, source)
            sources[spec.name] = source

        requested[spec.name] = value

        # Profile defaults are clamped to the host allowance as well: a
        # homelab-cpu profile inside a 2-CPU container must not request 4
        # intra-op threads.
        if spec.kind in ("int", "bytes"):
            lo = spec.lo
            hi = spec.hi
            if spec.thread:
                hi = budget if hi is None else min(hi, budget)
            bounded = int(value)
            if lo is not None and bounded < lo:
                bounded = lo
            if hi is not None and bounded > hi:
                bounded = hi
            if bounded != value:
                clamps.append(
                    f"{spec.name}: requested {value}, using {bounded} (bounds [{lo}, {hi}])"
                )
                value = bounded
        values[spec.name] = value

    # Concrete state paths follow an explicitly configured ``state_dir``.
    for name, sub in _STATE_DERIVED_PATHS.items():
        if sources[name] == "profile default" and sources["state_dir"] != "profile default":
            values[name] = str(Path(values["state_dir"]) / sub)
            sources[name] = "derived from state_dir"

    # Path values (env or profile default) are normalised identically.
    for spec in SETTING_SPECS:
        if spec.kind == "path":
            values[spec.name] = _parse_path(values[spec.name], spec.env)

    # Reduce the worker memory ceiling when the actual/cgroup memory are lower.
    if mem_limit is not None:
        ceiling = worker_memory_ceiling(values["worker_memory_max_bytes"], mem_limit)
        if ceiling != values["worker_memory_max_bytes"]:
            clamps.append(
                "worker_memory_max_bytes: requested "
                f"{values['worker_memory_max_bytes']}, using {ceiling} "
                f"(detected memory {mem_limit})"
            )
            values["worker_memory_max_bytes"] = ceiling

    return Settings(
        profile=profile,
        values=values,
        requested=requested,
        sources=sources,
        clamps=tuple(clamps),
        cpu_budget=budget,
        memory_limit_bytes=mem_limit,
    )


def settings(env: Mapping[str, str] | None = None, **kwargs: Any) -> Settings:
    """Alias for :func:`resolve_settings`."""
    return resolve_settings(env, **kwargs)


def resolve_state_paths(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Durable paths: state root, SQLite, spool, and worker heartbeat file.

    Resolved through the ordinary setting order (canonical environment name,
    aliases, profile default) with ``~`` expanded. The job store, artifact
    spool, worker, and admin CLI must read their paths from here rather than
    inventing environment names.
    """
    resolved = resolve_settings(env)
    state_dir = str(resolved.values["state_dir"])
    return {
        "state_dir": state_dir,
        "db_path": str(resolved.values["db_path"]),
        "spool_dir": str(resolved.values["spool_dir"]),
        "worker_state_path": str(Path(state_dir) / WORKER_STATE_FILENAME),
    }


def worker_state_path(env: Mapping[str, str] | None = None) -> Path:
    """Path to the separate worker's atomic health/heartbeat JSON document."""
    return Path(resolve_state_paths(env)["worker_state_path"])


def _offline_worker_state() -> dict[str, Any]:
    """Stable API view used when worker state is absent, stale, or invalid."""
    return {
        "schema_version": WORKER_STATE_SCHEMA_VERSION,
        "state": WORKER_OFFLINE_STATE,
        "heartbeat_at": None,
        "age_s": None,
        "worker_id": None,
        "active_work_id": None,
        "memory_rss_bytes": None,
        "memory_safe": None,
        "disk_free_bytes": None,
        "disk_safe": None,
        "last_error_code": None,
        "child_restart_count": 0,
        "stage_durations": {},
    }


_SAFE_WORKER_ERROR_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SAFE_WORKER_STAGE_HISTOGRAM = re.compile(
    r"^stage_(decode|download|align|asr|refine|format|reconcile|cache_lookup)_duration_seconds$"
)


def read_worker_state(
    env: Mapping[str, str] | None = None,
    *,
    now: float | None = None,
    stale_after_s: float | None = None,
) -> dict[str, Any]:
    """Read and validate the worker-owned state file without importing models.

    A missing, malformed, unsupported, or stale heartbeat is an ``offline``
    view. This is intentionally non-fatal to API startup and admission: the API
    may durably queue work while a worker is starting or unavailable. Only a
    fresh explicit unsafe state is an admission interlock.  Freshness uses
    the configured ``worker_lock_ttl_s`` unless ``stale_after_s`` is given
    (tests); persisted state spellings are normalised to the canonical
    schema states before validation.
    """
    ts = float(time.time() if now is None else now)
    if stale_after_s is None:
        try:
            stale_after_s = float(resolve_settings(env).worker_lock_ttl_s)
        except Exception:  # noqa: BLE001 - a bad env must not wedge health
            stale_after_s = WORKER_STATE_STALE_AFTER_S
    try:
        raw = json.loads(worker_state_path(env).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ConfigError):
        return _offline_worker_state()
    if not isinstance(raw, dict) or raw.get("schema_version") != WORKER_STATE_SCHEMA_VERSION:
        return _offline_worker_state()

    state = raw.get("state")
    if isinstance(state, str):
        state = _WORKER_STATE_ALIASES.get(state, state)
    heartbeat = raw.get("heartbeat_at")
    if isinstance(heartbeat, bool) or not isinstance(heartbeat, (int, float)):
        return _offline_worker_state()
    try:
        heartbeat_value = float(heartbeat)
    except (TypeError, ValueError, OverflowError):
        return _offline_worker_state()
    if (
        not isinstance(state, str)
        or state not in WORKER_STATES
        or not math.isfinite(heartbeat_value)
        or ts - heartbeat_value > max(0.0, float(stale_after_s))
        or heartbeat_value - ts > max(0.0, float(stale_after_s))
    ):
        return _offline_worker_state()

    worker_id = raw.get("worker_id")
    active_work_id = raw.get("active_work_id")
    memory_rss = raw.get("memory_rss_bytes")
    memory_safe = raw.get("memory_safe")
    disk_free = raw.get("disk_free_bytes")
    disk_safe = raw.get("disk_safe")
    error_code = raw.get("last_error_code")
    child_restart_count = raw.get("child_restart_count", 0)
    stage_durations: dict[str, dict[str, Any]] = {}
    raw_stage_durations = raw.get("stage_durations", {})
    if isinstance(raw_stage_durations, dict):
        for name, histogram in list(raw_stage_durations.items())[:8]:
            if not _SAFE_WORKER_STAGE_HISTOGRAM.fullmatch(str(name)) or not isinstance(histogram, dict):
                continue
            count = histogram.get("count")
            total = histogram.get("sum_seconds")
            infinite = histogram.get("infinite")
            buckets = histogram.get("buckets_le_seconds")
            if (
                type(count) is not int or count < 0
                or type(infinite) is not int or infinite < 0 or infinite > count
                or isinstance(total, bool) or not isinstance(total, (int, float))
                or not math.isfinite(float(total)) or total < 0
                or not isinstance(buckets, dict) or len(buckets) > 7
            ):
                continue
            safe_buckets = {
                str(bound): value
                for bound, value in buckets.items()
                if str(bound) in {"0.1", "0.5", "1.0", "5.0", "30.0", "120.0", "600.0"}
                and type(value) is int and 0 <= value <= count
            }
            stage_durations[str(name)] = {
                "count": count,
                "sum_seconds": float(total),
                "buckets_le_seconds": safe_buckets,
                "infinite": infinite,
            }
    if (
        (worker_id is not None and (not isinstance(worker_id, str) or len(worker_id) > 128))
        or (active_work_id is not None and (not isinstance(active_work_id, str) or len(active_work_id) > 128))
        or (memory_rss is not None and (type(memory_rss) is not int or memory_rss < 0))
        or not isinstance(memory_safe, bool)
        or (disk_free is not None and (type(disk_free) is not int or disk_free < 0))
        or not isinstance(disk_safe, bool)
        or (error_code is not None and (
            not isinstance(error_code, str) or not _SAFE_WORKER_ERROR_CODE.fullmatch(error_code)
        ))
        or type(child_restart_count) is not int
        or child_restart_count < 0
    ):
        return _offline_worker_state()
    return {
        "schema_version": WORKER_STATE_SCHEMA_VERSION,
        "state": state,
        "heartbeat_at": float(heartbeat),
        "age_s": round(max(0.0, ts - heartbeat_value), 3),
        "worker_id": worker_id,
        "active_work_id": active_work_id,
        "memory_rss_bytes": memory_rss,
        "memory_safe": memory_safe,
        "disk_free_bytes": disk_free,
        "disk_safe": disk_safe,
        "last_error_code": error_code,
        "child_restart_count": child_restart_count,
        "stage_durations": stage_durations,
    }


# ---------------------------------------------------------------------------
# Startup hook: thread-pool environment before native imports
# ---------------------------------------------------------------------------

_LAST_APPLY: dict[str, Any] = {}


def _export_value(name: str, value: Any) -> str:
    if name == "model_dtype":
        # Legacy readers see the dtype as the DEMUCS_FP32 boolean.
        return "true" if value == "fp32" else "false"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def apply_startup_environment(
    env: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    """Export the effective thread-pool/legacy environment **before** native imports.

    Call once at process start (``ttml_fixer.main`` does this first, before
    any route/service import pulls in torch or an OpenMP-backed library).

    Policy:

    * ``default`` profile: change nothing that was not explicitly requested -
      existing GPU deployments keep their exact behavior.
    * ``homelab-cpu`` profile: export ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS``
      / ``OPENBLAS_NUM_THREADS`` / ``NUMEXPR_NUM_THREADS`` and bridge resolved
      profile values to the legacy ``TTML_FIXER_*`` names that existing
      services read (batch sizes, transfer/decode workers, device, dtype,
      compile/preload flags).  Explicitly requested values always win and are
      exported over their aliases; existing values are never silently
      overwritten by profile defaults.

    Idempotent: re-running produces the same environment.
    """
    target = os.environ if env is None else env
    resolved = resolve_settings(target)
    exported: dict[str, str] = {}
    preserved: list[str] = []

    for name, names in ENV_EXPORTS.items():
        source = resolved.sources[name]
        explicit = source != "profile default"
        managed = resolved.profile != PROFILE_DEFAULT or explicit
        out = _export_value(name, resolved.values[name])
        for export_name in names:
            existing = target.get(export_name)
            if not managed:
                preserved.append(export_name)
                continue
            if existing is not None and str(existing).strip() and source == export_name:
                # The value came from this very name; already consistent.
                preserved.append(export_name)
                continue
            if existing is not None and str(existing).strip() and not explicit:
                preserved.append(export_name)
                continue
            target[export_name] = out
            exported[export_name] = out

    summary = {
        "profile": resolved.profile,
        "exported": exported,
        "preserved": tuple(preserved),
    }
    _LAST_APPLY.clear()
    _LAST_APPLY.update(summary)
    return summary


# ---------------------------------------------------------------------------
# Worker startup hook: torch intra/inter-op thread limits (once per process)
# ---------------------------------------------------------------------------

_WORKER_STATE: dict[str, Any] = {
    "torch_threads_initialized": False,
    "torch_intraop_threads": None,
    "torch_interop_threads": None,
    "thread_environment_applied": {},
    "device_initialized": None,
}
_torch_applied = False


def reset_worker_state() -> None:
    """Reset the recorded worker state (tests / supervisor restart)."""
    global _torch_applied
    _torch_applied = False
    _WORKER_STATE.update(
        {
            "torch_threads_initialized": False,
            "torch_intraop_threads": None,
            "torch_interop_threads": None,
            "thread_environment_applied": {},
            "device_initialized": None,
        }
    )


def initialized_worker_state() -> dict[str, Any]:
    """What the worker actually initialized (as opposed to what was requested)."""
    return dict(_WORKER_STATE)


def worker_startup(
    torch_module: Any = None,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    """Single worker-startup hook: thread-pool env + torch thread limits.

    Must be called **once**, at worker process start, before any torch work.
    It is idempotent and never changes process-global torch thread settings
    per job: subsequent calls are no-ops (torch thread settings are
    process-global and torch refuses to change inter-op threads after work
    has started).

    In the ``default`` profile nothing is applied unless explicitly
    requested, so existing GPU deployments are untouched.  ``torch_module``
    may be injected (tests pass a fake); otherwise torch is imported lazily
    here and only here.
    """
    global _torch_applied
    summary = apply_startup_environment(env)
    _WORKER_STATE["thread_environment_applied"] = dict(summary.get("exported", {}))
    resolved = resolve_settings(env)
    thread_specs = ("torch_intraop_threads", "torch_interop_threads")
    explicit = any(resolved.sources[n] != "profile default" for n in thread_specs)
    managed = resolved.profile != PROFILE_DEFAULT or explicit
    if _torch_applied or not managed:
        return {
            "profile": resolved.profile,
            "applied": _torch_applied,
            "managed": managed,
            "worker_state": initialized_worker_state(),
        }
    torch = torch_module if torch_module is not None else __import__("torch")
    intra = resolved.torch_intraop_threads
    inter = resolved.torch_interop_threads
    torch.set_num_threads(intra)
    torch.set_num_interop_threads(inter)
    _torch_applied = True
    _WORKER_STATE.update(
        {
            "torch_threads_initialized": True,
            "torch_intraop_threads": intra,
            "torch_interop_threads": inter,
        }
    )
    return {
        "profile": resolved.profile,
        "applied": True,
        "managed": True,
        "worker_state": initialized_worker_state(),
    }


# ---------------------------------------------------------------------------
# Effective-config diagnostics (secrets redacted)
# ---------------------------------------------------------------------------

_SECRET_RE = re.compile(r"(COOKIE|TOKEN|SECRET|PASSWORD|CREDENTIAL|API_?KEY)", re.I)
_EXTRA_SECRET_ENVS = (
    "YOUTUBE_COOKIES_FILE",
    "TTML_FIXER_FEEDBACK_PATH",
    "TTML_FIXER_YTDLP_COOKIE_FILE",
    "TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER",
)
_REDACTED = "<redacted>"


def _is_secret_name(name: str) -> bool:
    return bool(_SECRET_RE.search(name)) or name in _EXTRA_SECRET_ENVS


def diagnostics(
    env: Mapping[str, str] | None = None,
    *,
    torch_module: Any = None,
) -> dict[str, Any]:
    """Effective-configuration report with secrets redacted.

    Distinguishes the *requested* device/configuration (profile + environment,
    before host-aware clamping) from the *initialized worker state* (what the
    worker startup hook actually applied).  ``torch_module`` is accepted for
    testability and never imported here.
    """
    env = os.environ if env is None else env
    resolved = resolve_settings(env)
    environment: dict[str, str] = {}
    for key in sorted(env):
        if not (key.startswith("TTML_FIXER_") or key in _EXTRA_SECRET_ENVS):
            continue
        value = str(env[key])
        environment[key] = _REDACTED if (value.strip() and _is_secret_name(key)) else value
    return {
        "profile": resolved.profile,
        "requested": dict(resolved.requested),
        "effective": resolved.as_dict(),
        "sources": dict(resolved.sources),
        "clamps": list(resolved.clamps),
        "state_paths": resolve_state_paths(env),
        "host": {
            "cpu_count": os.cpu_count(),
            "cpu_budget": resolved.cpu_budget,
            "memory_limit_bytes": resolved.memory_limit_bytes,
        },
        "worker_state": initialized_worker_state(),
        "environment": environment,
        "secrets_redacted": True,
        "notes": [
            "'requested' is what the profile/environment asked for; 'effective' "
            "is after deterministic clamping to the host allowance.",
            "'worker_state' reports what the worker startup hook actually "
            "initialized; device_initialized stays null until the worker loads "
            "models.",
        ],
    }


# ---------------------------------------------------------------------------
# CLI: python -m ttml_fixer.config
# ---------------------------------------------------------------------------


def _cli(argv: Sequence[str] | None = None, stdout: Any = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ttml_fixer.config",
        description="Print the effective TTML Fixer configuration (secrets redacted).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit compact one-line JSON instead of indented JSON",
    )
    args = parser.parse_args(argv)
    report = diagnostics()
    text = json.dumps(report, indent=None if args.json else 2, sort_keys=True)
    print(text, file=sys.stdout if stdout is None else stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess smoke
    # Delegate to the canonical module instance so worker-state reporting is
    # consistent with what ``ttml_fixer.main`` applied during package import.
    try:
        from ttml_fixer.config import _cli as _canonical_cli
    except Exception:
        _canonical_cli = _cli
    raise SystemExit(_canonical_cli())
