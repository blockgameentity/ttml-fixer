"""Fault-injection and real-process tests against existing modules (roadmap R1.3).

These tests exercise the *real* ``result_cache`` and ``lease`` sources through
the ``test_support`` harness:

* corruption → treated as a miss, never an error (corrupt-as-miss);
* disk-full / permission failures via monkeypatched IO → harmless no-ops;
* duplicate requests → deterministic cache-key dedup and idempotent stores;
* lease expiry under a deterministic fake clock → exact expiry, renewal,
  ownership checks, and fencing generations;
* CPU-worker failure and restart → **actual OS processes** spawned via
  ``sys.executable`` running ``test_support/fake_worker.py``, so crash,
  forced kill, exit codes, and restart-with-new-PID are real process events.

Everything is offline and deterministic.  Durability tests against R2's
job store arrive with that store; the process harness is already shaped for
them (``WorkerHandle``, ``wait_for_path``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from test_support import clock as clock_mod
from test_support import loader, process

# Every test in this module must run offline: the guard fails the test on
# network access, model-stack imports, or weight loading.
pytestmark = pytest.mark.usefixtures("offline_guard")


def _fresh_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE", "true")
    monkeypatch.setenv("TTML_FIXER_RESULT_CACHE_DIR", str(tmp_path))
    return loader.load_service("result_cache")


_SCOPE = "shared:" + "a" * 64


def _identity(rc) -> dict:
    source_identity = {"provider": "fixture", "content_sha256": "f" * 64}
    payload = {
        "kind": "upload",
        "recording": {"provider_recording_id": "fixture-recording"},
        "inputs": {
            "lyrics_sha256": "1" * 64,
            "sentences_sha256": "2" * 64,
            "source_lines_sha256": "3" * 64,
            "lyrics_level": None,
            "locale": None,
        },
        "pipeline": {
            "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
            "configuration": {},
            "models": {},
            "models_resolved": True,
            "device_resolved": True,
            "cacheable": True,
        },
    }
    material = {
        "cache_identity_schema": 1,
        "key_kind": "verified_output",
        "scope": _SCOPE,
        "identity": payload,
        "source_identity": source_identity,
    }
    return {
        "schema": 1,
        "key_kind": "verified_output",
        "key": rc.identity_digest(material),
        "scope": _SCOPE,
        "identity": payload,
        "source_identity": source_identity,
        "schema_fingerprint": rc.identity_digest(
            {"cache_identity_schema": 1, "pipeline_schema": payload["pipeline"]["schema"]}
        ),
        "config_fingerprint": rc.identity_digest(payload["pipeline"]["configuration"]),
        "model_fingerprint": rc.identity_digest(payload["pipeline"]["models"]),
        "cacheable": True,
    }


def _key(rc, _tag: str = "a") -> str:
    return _identity(rc)["key"]


_RESULT = {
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


def _put(rc, key: str, result: dict = _RESULT) -> None:
    identity = _identity(rc)
    assert identity["key"] == key
    rc.put(key, result, scope=_SCOPE, identity=identity)


# ---------------------------------------------------------------------------
# result_cache: corruption is a miss, never an error
# ---------------------------------------------------------------------------


def test_result_cache_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rc = _fresh_cache(tmp_path, monkeypatch)
    key = _key(rc)
    _put(rc, key)
    assert rc.get(key, scope=_SCOPE) == _RESULT


@pytest.mark.parametrize(
    "corruption",
    [
        b"not json at all",
        b"{truncated",
        b"[]",  # wrong top-level type
        b'{"schema": 1, "key": "x", "status": "completed", "result": {}}',
        b'{"schema": 3, "key": "WRONG", "status": "completed", "result": {"ttml_content": "x"}}',
        b'{"schema": 3, "key": "KEY", "status": "failed", "result": {"ttml_content": "x"}}',
        b'{"schema": 3, "key": "KEY", "status": "completed", "result": "not-a-dict"}',
        b'{"schema": 3, "key": "KEY", "status": "completed", "result": {"ttml_content": ""}}',
        b'{"schema": 3, "key": "KEY", "status": "completed"}',  # missing result
    ],
)
def test_corrupt_cache_entry_is_treated_as_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: bytes
) -> None:
    rc = _fresh_cache(tmp_path, monkeypatch)
    key = _key(rc)
    _put(rc, key)
    assert rc.get(key, scope=_SCOPE) == _RESULT

    # Overwrite the entry with the corruption pattern (KEY substituted).
    path = tmp_path / f"{key}.json"
    path.write_bytes(corruption.replace(b"KEY", key.encode()).replace(b"WRONG", b"other"))

    # Corrupt-as-miss: None, never an exception, never a partial result.
    assert rc.get(key, scope=_SCOPE) is None


def test_missing_cache_entry_is_a_miss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rc = _fresh_cache(tmp_path, monkeypatch)
    assert rc.get("nope") is None


def test_regression_non_dict_cache_document_is_a_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a valid-JSON non-dict cache document must be a miss.

    ``result_cache.get`` used to raise ``AttributeError`` on documents like
    ``[]`` because it called ``.get`` on the decoded JSON without checking
    the shape first, violating the module's corrupt-as-miss contract.
    """
    rc = _fresh_cache(tmp_path, monkeypatch)
    key = _key(rc)
    for document in (b"[]", b'"just a string"', b"42", b"null"):
        (tmp_path / f"{key}.json").write_bytes(document)
        assert rc.get(key, scope=_SCOPE) is None  # never raises


def test_corrupt_recording_index_is_empty_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rc = _fresh_cache(tmp_path, monkeypatch)
    key = _key(rc)
    _put(rc, key)
    rc.index_recording("vid-a", key, scope=_SCOPE)
    assert rc.lookup_recording("vid-a") == _RESULT

    (tmp_path / "recording_index.json").write_bytes(b"{corrupt")
    assert rc.lookup_recording("vid-a") is None  # corrupt index -> empty

    # Recovery: the next index write rebuilds a valid document.
    rc.index_recording("vid-a", key, scope=_SCOPE)
    assert rc.lookup_recording("vid-a") == _RESULT


# ---------------------------------------------------------------------------
# result_cache: disk-full and permission failures must be harmless
# ---------------------------------------------------------------------------


def _break_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rc,
    target: str,
    exc: BaseException,
):
    """Break one IO entry point for the loaded result_cache module only.

    A delegating proxy replaces the module's ``os``/``tempfile`` binding so
    the failure is scoped to this module instance — the real global modules
    stay intact for the rest of the suite.
    """

    def boom(*_a, **_k):
        raise exc

    class _Proxy:
        def __init__(self, real, broken: str) -> None:
            self._real = real
            self._broken = broken

        def __getattr__(self, name: str):
            if name == self._broken:
                return boom
            return getattr(self._real, name)

    if target == "mkstemp":
        monkeypatch.setattr(rc, "tempfile", _Proxy(rc.tempfile, "mkstemp"))
    elif target in ("replace", "fsync"):
        monkeypatch.setattr(rc, "os", _Proxy(rc.os, target))
    elif target == "mkdir":
        monkeypatch.setattr(rc, "cache_dir", lambda: _FailingDir(tmp_path / "cache", exc))
    else:  # pragma: no cover - guard against typos in the table below
        raise AssertionError(target)


class _FailingDir:
    """Stand-in cache dir whose ``mkdir`` fails like a read-only filesystem.

    Path arithmetic delegates to a real (nonexistent) base directory so the
    rest of the module's IO paths behave exactly as with a real cache dir.
    """

    def __init__(self, base: Path, exc: BaseException) -> None:
        self._base = base
        self._exc = exc

    def mkdir(self, *_a, **_k):
        raise self._exc

    def __truediv__(self, other: str) -> Path:
        return self._base / other


@pytest.mark.parametrize(
    "target,exc",
    [
        ("mkstemp", OSError(28, "No space left on device")),
        ("replace", OSError(28, "No space left on device")),
        ("fsync", OSError(28, "No space left on device")),
        ("mkdir", PermissionError(13, "Permission denied")),
        ("replace", PermissionError(13, "Permission denied")),
    ],
)
def test_store_io_failures_are_harmless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, exc: OSError
) -> None:
    rc = _fresh_cache(tmp_path, monkeypatch)
    key = _key(rc)
    _break_io(tmp_path, monkeypatch, rc, target, exc)

    # put() must swallow the failure: a successful job must never fail
    # because caching broke.
    _put(rc, key)
    assert rc.get(key, scope=_SCOPE) is None

    # The same must hold for the recording index.
    rc.index_recording("vid-a", key, scope=_SCOPE)
    assert rc.lookup_recording("vid-a") is None


def test_index_io_failures_are_harmless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rc = _fresh_cache(tmp_path, monkeypatch)
    key = _key(rc)
    _put(rc, key)
    ok = rc.lookup_recording("vid-a")
    assert ok is None

    monkeypatch.setattr(rc, "os", _BreakIndex(rc.os))
    rc.index_recording("vid-a", key, scope=_SCOPE)  # must not raise
    assert rc.lookup_recording("vid-a") is None


class _BreakIndex:
    """``os`` proxy whose ``replace`` fails: index writes must be harmless."""

    def __init__(self, real) -> None:
        self._real = real

    def __getattr__(self, name: str):
        if name == "replace":
            def boom(*_a, **_k):
                raise OSError(28, "No space left on device")

            return boom
        return getattr(self._real, name)


# ---------------------------------------------------------------------------
# result_cache: duplicate requests share one deterministic entry (dedup)
# ---------------------------------------------------------------------------


def test_duplicate_requests_share_one_cache_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rc = _fresh_cache(tmp_path, monkeypatch)
    # Same inputs -> same key; the cache entry is the dedup unit.
    assert _key(rc) == _key(rc)
    key = _key(rc)

    _put(rc, key)
    _put(rc, key)  # duplicate submission is idempotent

    assert len(list(tmp_path.glob("*.json"))) == 1
    assert rc.get(key, scope=_SCOPE) == _RESULT


def test_concurrent_duplicate_puts_and_gets_stay_consistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rc = _fresh_cache(tmp_path, monkeypatch)
    key = _key(rc)
    errors: list[BaseException] = []
    seen: list = []
    barrier = threading.Barrier(8)

    def writer() -> None:
        try:
            barrier.wait(timeout=10)
            _put(rc, key)
        except BaseException as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    def reader() -> None:
        try:
            barrier.wait(timeout=10)
            seen.append(rc.get(key, scope=_SCOPE))
        except BaseException as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=writer) for _ in range(4)]
    threads += [threading.Thread(target=reader) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert not errors
    # Readers observe a miss or the complete result, never a partial one.
    for value in seen:
        assert value is None or value == _RESULT
    assert rc.get(key, scope=_SCOPE) == _RESULT
    assert len(list(tmp_path.glob("*.json"))) == 1


# ---------------------------------------------------------------------------
# Lease expiry under a deterministic fake clock
# ---------------------------------------------------------------------------


def test_lease_expiry_under_fake_clock_is_exact() -> None:
    clk = clock_mod.FakeClock(start=0.0)
    lease = clock_mod.TimedLease(clk, ttl=10.0)

    first = lease.acquire("job-a")
    assert first.generation == 1
    with pytest.raises(clock_mod.LeaseHeldError):
        lease.acquire("job-b")

    # Renewal moves the expiry; the hold survives its original deadline.
    clk.advance(8.0)
    assert lease.renew("job-a").expires_at == 18.0
    clk.advance(8.0)  # t=16 < 18
    live = lease.current()
    assert live is not None and live.owner == "job-a"

    # Expiry is exact, not approximate: lapsed at t=18.
    clk.advance(2.0)
    assert lease.current() is None
    with pytest.raises(clock_mod.LeaseExpiredError):
        lease.renew("job-a")

    # Takeover after expiry bumps the fencing generation, so a stale holder
    # can never publish under the old generation.
    second = lease.acquire("job-b")
    assert (second.owner, second.generation) == ("job-b", 2)

    # Ownership is enforced for both renewal and release.
    with pytest.raises(clock_mod.LeaseOwnershipError):
        lease.renew("job-a")
    with pytest.raises(clock_mod.LeaseOwnershipError):
        lease.release("job-a")
    assert lease.release("job-b") is True
    assert lease.release("job-b") is False


# ---------------------------------------------------------------------------
# CPU-worker failure and restart — real OS processes
# ---------------------------------------------------------------------------


def test_worker_crash_reports_failure_exit_code(tmp_path: Path) -> None:
    run = process.run_worker("crash", timeout=30)
    assert run.returncode != 0
    assert "crashed on purpose" in run.stderr
    assert run.pid and run.pid > 0


def test_worker_silent_exit_code_is_visible(tmp_path: Path) -> None:
    run = process.run_worker("exit", "7", timeout=30)
    assert run.returncode == 7


def test_forced_kill_terminates_long_running_worker() -> None:
    handle = process.WorkerHandle("sleep", "120", timeout=30)
    handle.spawn()
    assert handle.running
    result = handle.wait_killed(timeout=30)
    assert not handle.running
    assert result.returncode != 0  # killed, did not complete its sleep


def test_worker_restart_after_failure_completes_work(tmp_path: Path) -> None:
    result_file = tmp_path / "result.txt"
    fail_file = tmp_path / "fail-marker"
    fail_file.touch()

    # Attempt 1: sees the fail marker and dies without publishing.
    first = process.run_worker(
        "work", str(result_file), "--fail-file", str(fail_file), timeout=30
    )
    assert first.returncode == 4
    assert not result_file.exists()

    # Restart: the new OS process (new PID) completes the work.
    fail_file.unlink()
    second = process.run_worker(
        "work", str(result_file), "--fail-file", str(fail_file), timeout=30
    )
    assert second.returncode == 0
    assert result_file.read_text() == "done"
    assert first.pid != second.pid  # genuinely a fresh process


def test_worker_killed_mid_store_write_publishes_nothing(tmp_path: Path) -> None:
    """A worker dying between temp-write and atomic replace must publish nothing.

    This is the process-level rehearsal of the durability gate: an
    interrupted attempt cannot publish stale/partial results.  The fake
    worker drives the real ``result_cache`` write path and hard-exits
    (``os._exit``) right before ``os.replace``.
    """
    services = str(loader.services_dir())
    cache_dir = tmp_path / "cache"

    crashed = process.run_worker(
        "store-put",
        "--services-dir", services,
        "--cache-dir", str(cache_dir),
        "--key", "k1",
        "--ttml", "<tt>partial",
        "--crash-after-temp",
        timeout=30,
    )
    assert crashed.returncode == 9  # os._exit(9), no clean shutdown
    # The temp file is on disk but nothing was published under the key.
    assert list(cache_dir.glob(".result-*.tmp"))
    assert not (cache_dir / "k1.json").exists()

    check = process.run_worker(
        "store-get",
        "--services-dir", services,
        "--cache-dir", str(cache_dir),
        "--key", "k1",
        timeout=30,
    )
    assert check.returncode == 0
    payload = check.json_lines()[0]
    assert payload["found"] is False


def test_store_entry_written_by_one_process_is_readable_by_another(tmp_path: Path) -> None:
    """Cross-process round trip preserves a trusted scoped cache entry."""
    services = str(loader.services_dir())
    cache_dir = tmp_path / "cache"
    rc = loader.load_service("result_cache")
    identity = _identity(rc)
    key = identity["key"]
    script = r'''
import importlib.util, json, os, sys
services, cache_dir, key, mode, identity_json = sys.argv[1:]
identity = json.loads(identity_json)
os.environ["TTML_FIXER_RESULT_CACHE"] = "true"
os.environ["TTML_FIXER_RESULT_CACHE_DIR"] = cache_dir
spec = importlib.util.spec_from_file_location("_offline_result_cache", os.path.join(services, "result_cache.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
scope = "shared:" + "a" * 64
if mode == "put":
    result = {
        "status": "completed", "ttml_content": "<tt>complete",
        "words": [{"word": "fixture", "verification_state": "verified_agreement"}],
        "degraded": [], "non_acoustic": False,
        "provenance": {"non_acoustic_output": False, "acoustic_timing_evidence": "acoustic"},
        "verification": {"verified_agreement": 1, "total": 1},
    }
    rc.put(key, result, scope=scope, identity=identity)
    print(json.dumps({"stored": rc.get(key, scope=scope) == result}))
else:
    print(json.dumps({"result": rc.get(key, scope=scope)}))
'''

    def run(mode: str):
        env = os.environ.copy()
        env["TTML_FIXER_RESULT_CACHE"] = "true"
        env["TTML_FIXER_RESULT_CACHE_DIR"] = str(cache_dir)
        child = subprocess.Popen(
            [sys.executable, "-c", script, services, str(cache_dir), key, mode, json.dumps(identity)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        stdout, stderr = child.communicate(timeout=30)
        assert child.returncode == 0, stderr
        return child.pid, json.loads(stdout)

    writer_pid, written = run("put")
    reader_pid, read = run("get")
    assert writer_pid > 0 and reader_pid != writer_pid
    assert written["stored"] is True
    assert read["result"]["ttml_content"] == "<tt>complete"


def test_worker_output_json_lines_are_parseable(tmp_path: Path) -> None:
    run = process.run_worker("ok", timeout=30)
    lines = run.json_lines()
    assert len(lines) == 1
    assert lines[0]["status"] == "ok"
    # JSON strictness: the harness parses with stdlib json (strict by default).
    assert json.loads(json.dumps(lines[0])) == lines[0]


def test_wait_for_path_is_bounded(tmp_path: Path) -> None:
    target = tmp_path / "later.txt"
    assert process.wait_for_path(target, timeout=0.05) is False
    target.touch()
    assert process.wait_for_path(target, timeout=5) is True
