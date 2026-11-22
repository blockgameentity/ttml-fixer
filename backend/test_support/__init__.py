"""Reusable offline test infrastructure for the ttml-fixer backend.

This package is the R1 deliverable that later roadmap waves (R2-R7) import
instead of hand-rolling fixtures.  It is deliberately **stdlib-first**:
nothing here imports torch, numpy, transformers, or any model stack, and
nothing here touches the network.

Contents
--------
``wav``
    Deterministic PCM WAV generators (stdlib ``wave``): silence, impulses,
    tones, alternating activity, leading/trailing padding, and sample-rate /
    channel variations.  Expected sample locations are *DSP fixtures* —
    synthetic signal expectations, never sung-word acoustic gold.
``fakes``
    Scriptable fakes for pipeline stages: ASR, aligner, separator,
    downloader, and model loader.  Controlled outputs, failure modes
    (return-this-then-raise), blocking events, call counters, recorded call
    args, and deterministic operation IDs.
``clock``
    ``FakeClock`` for deterministic time control and ``TimedLease``, a small
    expiring-lease primitive (with renewal and fencing generations) that
    demonstrates deterministic lease expiry now and rehearses the contract
    R2's durable job-store lease will implement.
``guard``
    The offline guard: fails the test on any network access, model-stack
    import, or weight-loading entry point.  Usable as a context manager or
    as the ``offline`` / ``offline_guard`` pytest fixtures.
``loader``
    Standalone loader for the stdlib-only service modules (``result_cache``,
    ``lease``) so tests can exercise the real source without executing
    ``ttml_fixer/__init__`` (which imports the FastAPI app and torch).
``process``
    Subprocess harness that spawns real OS processes running
    ``fake_worker.py`` via ``sys.executable``, so crash / exit / restart
    behaviour is exercised cross-platform at the process level.
``fake_worker``
    The tiny standalone fake worker script used by ``process``.

Package name: ``test_support`` (chosen over ``fixtures/`` so the name states
its purpose — test-only infrastructure — and cannot be confused with pytest
fixtures or runtime code).  See ``README.md`` in this directory for the
public API summary later waves should build on.

Conventions
-----------
* Everything is deterministic; there is no randomness anywhere in this
  package (no seeds needed because nothing is random).
* Everything is cheap: no audio decoding, no model loading, no subprocesses
  unless a test explicitly asks for one via ``process``.
* Everything is cross-platform (Windows / POSIX): subprocess control uses
  ``sys.executable`` and ``kill()`` only, never POSIX-only signals.
"""

from .clock import (
    FakeClock,
    LeaseExpiredError,
    LeaseHeldError,
    LeaseInfo,
    LeaseOwnershipError,
    TimedLease,
)
from .fakes import (
    Block,
    Call,
    FakeAligner,
    FakeASR,
    FakeDownloader,
    FakeModelHandle,
    FakeModelLoader,
    FakeSeparator,
    FakeTimeout,
    Invoke,
    Outcome,
    Raise,
    Return,
    ScriptedFake,
    blocks_until,
    calls_back,
    raises,
    returns,
)
from .guard import (
    DEFAULT_BLOCKED_IMPORTS,
    DEFAULT_WEIGHT_LOADERS,
    BlockedImport,
    NetworkAccessViolation,
    WeightLoadViolation,
    guard_offline,
    offline,
    offline_guard,
)
from .loader import load_service, services_dir
from .process import (
    WorkerHandle,
    WorkerResult,
    run_worker,
    wait_for_path,
    worker_script,
)
from .wav import (
    VARIANT_SPECS,
    SignalEvent,
    WavFixture,
    WavSpec,
    alternating_activity,
    concat,
    encode_wav,
    impulses,
    nonzero_sample_indices,
    padded,
    read_wav,
    rms,
    silence,
    tone,
    variant_specs,
)

__all__ = [
    # clock
    "FakeClock",
    "LeaseExpiredError",
    "LeaseHeldError",
    "LeaseInfo",
    "LeaseOwnershipError",
    "TimedLease",
    # fakes
    "Block",
    "Call",
    "FakeAligner",
    "FakeASR",
    "FakeDownloader",
    "FakeModelHandle",
    "FakeModelLoader",
    "FakeSeparator",
    "FakeTimeout",
    "Invoke",
    "Outcome",
    "Raise",
    "Return",
    "ScriptedFake",
    "blocks_until",
    "calls_back",
    "raises",
    "returns",
    # guard
    "DEFAULT_BLOCKED_IMPORTS",
    "DEFAULT_WEIGHT_LOADERS",
    "BlockedImport",
    "NetworkAccessViolation",
    "WeightLoadViolation",
    "guard_offline",
    "offline",
    "offline_guard",
    # loader
    "load_service",
    "services_dir",
    # process
    "WorkerHandle",
    "WorkerResult",
    "run_worker",
    "wait_for_path",
    "worker_script",
    # wav
    "VARIANT_SPECS",
    "SignalEvent",
    "WavFixture",
    "WavSpec",
    "alternating_activity",
    "concat",
    "encode_wav",
    "impulses",
    "nonzero_sample_indices",
    "padded",
    "read_wav",
    "rms",
    "silence",
    "tone",
    "variant_specs",
]
