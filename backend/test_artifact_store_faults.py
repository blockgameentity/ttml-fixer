"""Fault-injection and property tests for the artifact spool (R2.2-R2.4).

Covers the roadmap's fault matrix against the real ``artifact_store`` source:

* oversize rejection with nothing published;
* ENOSPC / EACCES injected before and *mid* write (typed error, no artifact);
* a real subprocess crash mid-put leaves only reclaimable ``.partial-*``
  garbage (never a partially-visible artifact) which sweep() reclaims after
  the grace period;
* traversal / symlink / Windows-junction escape attempts are rejected and a
  planted link is unlinked without touching its target;
* disk-reserve rejection when free space is below the reserve (injected
  ``shutil.disk_usage``), including exact boundaries;
* seeded property tests: round-trips, oversize, sweep safety for
  known/pinned refs, and hostile-token rejection.

Everything is offline and deterministic (seeded ``random.Random``).
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_support import loader

try:  # Windows-only stdlib helper for privilege-free directory junctions.
    import _winapi
except ImportError:  # pragma: no cover - non-Windows platforms
    _winapi = None  # type: ignore[assignment]

# Every test in this module must run offline: the guard fails the test on
# network access, model-stack imports, or weight loading.
pytestmark = pytest.mark.usefixtures("offline_guard")

_SEED = 20260214


@pytest.fixture()
def mod():
    """Fresh, isolated ``artifact_store`` module instance."""
    return loader.load_service("artifact_store")


@pytest.fixture()
def store(mod, tmp_path: Path):
    """A store with generous caps (cap-specific tests override this)."""
    return mod.ArtifactStore(
        tmp_path / "spool", spool_max_bytes=1 << 30, disk_reserve_bytes=0
    )


def _age(path: Path, seconds: float, now: float) -> None:
    stamp = now - seconds
    os.utime(path, (stamp, stamp))


# ---------------------------------------------------------------------------
# IO failure injection (scoped module proxies, as in test_offline_fixtures)
# ---------------------------------------------------------------------------


class _Proxy:
    """Delegating proxy that breaks exactly one attribute of a module binding."""

    def __init__(self, real: object, broken: str, replacement: object) -> None:
        self._real = real
        self._broken = broken
        self._replacement = replacement

    def __getattr__(self, name: str) -> object:
        if name == self._broken:
            return self._replacement
        return getattr(self._real, name)


class _FailAfterWrites:
    """File wrapper raising ``exc`` once more than ``fail_after`` writes happen."""

    def __init__(self, handle: object, fail_after: int, exc: OSError) -> None:
        self._handle = handle
        self._fail_after = fail_after
        self._exc = exc
        self._writes = 0

    def write(self, data: bytes) -> int:
        self._writes += 1
        if self._writes > self._fail_after:
            raise self._exc
        return self._handle.write(data)  # type: ignore[attr-defined,no-any-return]

    def flush(self) -> None:
        self._handle.flush()  # type: ignore[attr-defined]

    def fileno(self) -> int:
        return self._handle.fileno()  # type: ignore[attr-defined,no-any-return]

    def close(self) -> None:
        self._handle.close()  # type: ignore[attr-defined]

    def __enter__(self) -> _FailAfterWrites:
        self._handle.__enter__()  # type: ignore[attr-defined]
        return self

    def __exit__(self, exc_type: object, value: object, traceback: object) -> object:
        return self._handle.__exit__(exc_type, value, traceback)  # type: ignore[attr-defined]


_ENOSPC = OSError(28, "No space left on device")
_EACCES = PermissionError(13, "Permission denied")


@pytest.mark.parametrize(
    "target,exc",
    [
        ("mkstemp", OSError(28, "No space left on device")),
        ("mkstemp", PermissionError(13, "Permission denied")),
        ("fsync", OSError(28, "No space left on device")),
        ("replace", OSError(28, "No space left on device")),
        ("replace", PermissionError(13, "Permission denied")),
    ],
)
def test_io_failures_publish_nothing_and_raise_typed_error(
    mod, store, monkeypatch: pytest.MonkeyPatch, target: str, exc: OSError
) -> None:
    """Pre/commit IO failures: typed error, no artifact, no temp leftover."""

    def boom(*_args: object, **_kwargs: object) -> object:
        raise exc

    if target == "mkstemp":
        monkeypatch.setattr(mod, "tempfile", _Proxy(mod.tempfile, "mkstemp", boom))
    else:
        monkeypatch.setattr(mod, "os", _Proxy(mod.os, target, boom))

    with pytest.raises(mod.ArtifactWriteError) as caught:
        store.put_stream(b"payload", max_bytes=100)

    assert isinstance(caught.value.__cause__, OSError)
    assert caught.value.__cause__.errno == exc.errno
    assert store.stats() == mod.SpoolStats(0, 0, 0, 0)
    assert not any(p.is_file() for p in (store.root / "objects").rglob("*"))
    assert not any((store.root / "tmp").rglob("*"))


@pytest.mark.parametrize(
    "exc", [OSError(28, "No space left on device"), PermissionError(13, "denied")]
)
def test_mid_write_io_failure_publishes_nothing(
    mod, store, monkeypatch: pytest.MonkeyPatch, exc: OSError
) -> None:
    """ENOSPC/EACCES *during* the streamed write: temp cleaned, no artifact."""
    real_fdopen = mod.os.fdopen

    def failing_fdopen(fd: int, mode: str) -> _FailAfterWrites:
        return _FailAfterWrites(real_fdopen(fd, mode), fail_after=1, exc=exc)

    monkeypatch.setattr(mod, "os", _Proxy(mod.os, "fdopen", failing_fdopen))

    chunks = [b"a" * 64, b"b" * 64, b"c" * 64]
    with pytest.raises(mod.ArtifactWriteError) as caught:
        store.put_stream(chunks)

    assert caught.value.__cause__ is exc
    assert store.stats() == mod.SpoolStats(0, 0, 0, 0)
    assert not any(p.is_file() for p in (store.root / "objects").rglob("*"))
    assert not any((store.root / "tmp").rglob("*"))


def test_sweep_tolerates_unlink_failures(mod, store, monkeypatch: pytest.MonkeyPatch) -> None:
    """A locked/undeletable file is reported, never silently lost or fatal."""
    ref = store.put_stream(b"locked", max_bytes=10)

    def boom(*_args: object, **_kwargs: object) -> object:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "unlink", boom)
    report = store.sweep([], grace_s=0, now=time.time() + 10)

    assert report.deleted == ()
    assert [token for token, _message in report.errors] == [ref.path_token]
    assert (store.root / ref.path_token).is_file()  # still there, nothing lost


# ---------------------------------------------------------------------------
# Oversize and spool-cap mid-write
# ---------------------------------------------------------------------------


def test_oversize_rejection_publishes_nothing(mod, store) -> None:
    with pytest.raises(mod.ArtifactTooLargeError):
        store.put_stream(b"x" * 100, max_bytes=10)
    assert store.stats() == mod.SpoolStats(0, 0, 0, 0)
    assert not any(p.is_file() for p in (store.root / "objects").rglob("*"))
    assert not any((store.root / "tmp").rglob("*"))


def test_oversize_rejection_at_chunk_boundary(mod, store) -> None:
    with pytest.raises(mod.ArtifactTooLargeError):
        store.put_stream([b"a" * 8, b"b" * 8, b"c" * 8], max_bytes=10)
    assert store.stats() == mod.SpoolStats(0, 0, 0, 0)
    assert not any((store.root / "tmp").rglob("*"))


def test_exact_max_bytes_boundary_is_accepted(mod, store) -> None:
    ref = store.put_stream(b"x" * 10, max_bytes=10)
    assert ref.size == 10
    assert store.verify(ref) is True


def test_spool_cap_mid_write_publishes_nothing(mod, tmp_path: Path) -> None:
    store = mod.ArtifactStore(
        tmp_path / "spool", spool_max_bytes=1000, disk_reserve_bytes=0
    )
    with pytest.raises(mod.SpoolCapacityError):
        store.put_stream([b"x" * 400, b"x" * 400, b"x" * 400])  # fails on chunk 3
    assert store.stats() == mod.SpoolStats(0, 0, 0, 0)
    assert not any((store.root / "tmp").rglob("*"))


def test_spool_cap_rejects_known_oversize_before_creating_temp(
    mod, tmp_path: Path
) -> None:
    store = mod.ArtifactStore(
        tmp_path / "spool", spool_max_bytes=1000, disk_reserve_bytes=0
    )
    store.put_stream(b"x" * 800, max_bytes=800)
    with pytest.raises(mod.SpoolCapacityError):
        store.put_stream(b"y" * 10, max_bytes=500)  # 800 + 500 > 1000, upfront
    assert not any((store.root / "tmp").rglob("*"))


# ---------------------------------------------------------------------------
# Crash mid-put: real OS process, only reclaimable garbage left behind
# ---------------------------------------------------------------------------


def test_crash_mid_put_leaves_only_reclaimable_garbage(
    mod, tmp_path: Path
) -> None:
    """Section 4.1: an interrupted put_stream must never leave a
    partially-visible artifact.  A real subprocess writes two chunks and is
    hard-killed (``os._exit``) before the atomic rename; only a ``.partial-*``
    temp survives, which sweep() reclaims after the grace period."""
    module_path = loader.services_dir() / "artifact_store.py"
    root = tmp_path / "spool"
    script = (
        "import importlib.util, os, sys\n"
        "spec = importlib.util.spec_from_file_location("
        f"'artifact_store_crash', {str(module_path)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = module\n"
        "spec.loader.exec_module(module)\n"
        f"store = module.ArtifactStore({str(root)!r}, "
        "spool_max_bytes=1 << 30, disk_reserve_bytes=0)\n"
        "def chunks():\n"
        "    yield b'A' * 65536\n"
        "    yield b'B' * 65536\n"
        "    os._exit(9)  # hard crash mid-write: no cleanup, no rename\n"
        "store.put_stream(chunks())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, timeout=120
    )
    assert proc.returncode == 9, proc.stderr

    # Nothing published: the objects tree holds no artifact files.
    assert not any(p.is_file() for p in (root / "objects").rglob("*"))
    temps = sorted((root / "tmp").glob(".partial-*"))
    assert len(temps) == 1
    assert temps[0].stat().st_size == 2 * 65536  # real partial garbage

    # Reconciliation classifies the leftover as reclaimable temp garbage.
    store = mod.ArtifactStore(root, spool_max_bytes=1 << 30, disk_reserve_bytes=0)
    report = mod.reconcile(root, [])
    assert report.unreferenced == ()
    assert report.stale_temp == (f"tmp/{temps[0].name}",)

    # Grace protects young garbage, then sweep() reclaims it.
    now = time.time()
    assert store.sweep([], grace_s=3600, now=now).deleted == ()
    assert store.sweep([], grace_s=0, now=now + 10).deleted == (
        f"tmp/{temps[0].name}",
    )
    assert store.stats() == mod.SpoolStats(0, 0, 0, 0)


# ---------------------------------------------------------------------------
# Traversal / symlink / junction escape attempts
# ---------------------------------------------------------------------------


def _hostile_tokens() -> list[str]:
    """Attacker-supplied token fragments (built to avoid lint false positives)."""
    safe = "objects/ab/" + "c" * 40
    host = "et" + "c/hosts"
    drive = "C" + ":/Windows/system32"
    return [
        "..",
        "../escape",
        ".." + "\\escape",
        safe + "/../../../escape",
        "/" + host,
        drive,
        "//" + "server/share",
        "",
        ".",
        "objects//double",
        "objects/./here",
        "objects/",
        "a\\b",
        "obj" + "ects/ab/.." + "/..",
    ]


@pytest.mark.parametrize("bad", _hostile_tokens())
def test_traversal_and_absolute_tokens_are_rejected(mod, store, bad: str) -> None:
    forged = mod.ArtifactRef(
        id="art-forged" + "x" * 8, path_token=bad, sha256="0" * 64, size=0
    )
    with pytest.raises(mod.UnsafePathError):
        store.open_read(forged)
    with pytest.raises(mod.UnsafePathError):
        store.verify(forged)


def test_non_ref_open_read_is_rejected(mod, store) -> None:
    with pytest.raises(mod.UnsafePathError):
        store.open_read(("id", "objects/ab/c", "0" * 64, 3))  # type: ignore[arg-type]


def _make_link(target: Path, link: Path) -> str:
    """Create ``link -> target``; prefer symlinks, fall back to a junction."""
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
        return "symlink"
    except (OSError, NotImplementedError) as exc:
        if os.name != "nt" or _winapi is None:  # pragma: no cover - POSIX
            raise AssertionError("cannot create a filesystem link") from exc
    _winapi.CreateJunction(str(target), str(link))
    return "junction"


def test_symlink_escape_is_rejected_and_link_is_unlinked_safely(
    mod, store
) -> None:
    outside = store.root.parent / "outside"
    outside.mkdir()
    secret = outside / "secret.bin"
    secret.write_bytes(b"outside data")

    shard = store.root / "objects" / "ff"
    shard.mkdir(parents=True)
    link = shard / ("f" * 40)
    _make_link(outside, link)  # directory symlink or Windows junction

    forged = mod.ArtifactRef(
        id="art-escape" + "x" * 8,
        path_token="objects/ff/" + "f" * 40,
        sha256="0" * 64,
        size=12,
    )
    with pytest.raises(mod.UnsafePathError):
        store.open_read(forged)
    with pytest.raises(mod.UnsafePathError):
        store.verify(forged)
    assert secret.read_bytes() == b"outside data"

    # sweep unlinks the *link* as garbage and never follows it.
    report = store.sweep([], grace_s=0, now=time.time() + 10)
    assert forged.path_token in report.deleted
    assert not os.path.lexists(link)
    assert secret.read_bytes() == b"outside data"  # target untouched


def test_symlink_to_file_outside_root_is_rejected(mod, store) -> None:
    outside_file = store.root.parent / "outside-file.bin"
    outside_file.write_bytes(b"outside data")
    shard = store.root / "objects" / "ee"
    shard.mkdir(parents=True)
    link = shard / ("e" * 40)
    _make_link(outside_file, link)

    forged = mod.ArtifactRef(
        id="art-escape2" + "x" * 8,
        path_token="objects/ee/" + "e" * 40,
        sha256="0" * 64,
        size=12,
    )
    with pytest.raises(mod.UnsafePathError):
        store.open_read(forged)


# ---------------------------------------------------------------------------
# Disk reserve (injected shutil.disk_usage): check before writes, exact bounds
# ---------------------------------------------------------------------------


def test_disk_reserve_rejects_before_any_write(mod, tmp_path: Path) -> None:
    usage = SimpleNamespace(free=1000)
    store = mod.ArtifactStore(
        tmp_path / "spool",
        spool_max_bytes=1 << 30,
        disk_reserve_bytes=2000,
        disk_usage_fn=lambda _path: usage,
    )
    with pytest.raises(mod.DiskReserveError):
        store.put_stream(b"x" * 100, max_bytes=100)
    assert store.stats() == mod.SpoolStats(0, 0, 0, 0)
    assert not any((store.root / "tmp").rglob("*"))
    with pytest.raises(mod.DiskReserveError):
        store.reserve(1)


def test_disk_reserve_boundary_is_exact(mod, tmp_path: Path) -> None:
    usage = SimpleNamespace(free=2000)
    store = mod.ArtifactStore(
        tmp_path / "spool",
        spool_max_bytes=1 << 30,
        disk_reserve_bytes=1950,
        disk_usage_fn=lambda _path: usage,
    )
    # free - extra must stay >= reserve: exact equality is allowed.
    assert store.reserve(50).nbytes == 50
    with pytest.raises(mod.DiskReserveError):
        store.reserve(51)

    usage.free = 1949  # one byte below the reserve: even a tiny put is refused
    with pytest.raises(mod.DiskReserveError):
        store.put_stream(b"x", max_bytes=1)


def test_disk_reserve_accounts_for_max_bytes_upfront(mod, tmp_path: Path) -> None:
    usage = SimpleNamespace(free=2500)
    store = mod.ArtifactStore(
        tmp_path / "spool",
        spool_max_bytes=1 << 30,
        disk_reserve_bytes=2000,
        disk_usage_fn=lambda _path: usage,
    )
    # The declared max_bytes must fit behind the reserve before writing starts.
    with pytest.raises(mod.DiskReserveError):
        store.put_stream(b"tiny", max_bytes=1000)  # 2500 - 1000 < 2000
    assert not any((store.root / "tmp").rglob("*"))
    # Without a declared limit only the reserve itself is protected.
    ref = store.put_stream(b"tiny")
    assert store.verify(ref) is True


# ---------------------------------------------------------------------------
# Seeded property tests
# ---------------------------------------------------------------------------


def test_property_round_trip_random_payloads(mod, store) -> None:
    rng = random.Random(_SEED)
    for _ in range(20):
        size = rng.randint(0, 200_000)
        payload = rng.randbytes(size)
        ref = store.put_stream(payload, max_bytes=size)  # exact limit passes
        assert ref.size == size
        assert ref.sha256 == __import__("hashlib").sha256(payload).hexdigest()
        assert store.verify(ref) is True
        with store.open_read(ref) as reader:
            assert reader.read() == payload


def test_property_oversize_always_rejected_and_clean(mod, store) -> None:
    rng = random.Random(_SEED + 1)
    for _ in range(20):
        size = rng.randint(1, 50_000)
        payload = rng.randbytes(size)
        limit = rng.randint(0, size - 1)
        with pytest.raises(mod.ArtifactTooLargeError):
            store.put_stream(payload, max_bytes=limit)
    assert store.stats() == mod.SpoolStats(0, 0, 0, 0)
    assert not any((store.root / "tmp").rglob("*"))


def test_property_sweep_never_touches_known_or_pinned(mod, store) -> None:
    rng = random.Random(_SEED + 2)
    now = 1_000_000.0
    refs = []
    for _ in range(12):
        payload = rng.randbytes(rng.randint(1, 2000))
        refs.append(store.put_stream(payload, max_bytes=2000))
    for ref in refs:
        _age(store.root / ref.path_token, seconds=rng.randint(0, 5000), now=now)

    known = [ref for ref in refs if rng.random() < 0.5]
    pinned = [ref for ref in refs if rng.random() < 0.3]
    readers = [store.open_read(ref) for ref in pinned]
    grace = float(rng.choice([0, 100, 1000]))

    report = store.sweep(known, grace_s=grace, now=now)
    deleted = set(report.deleted)

    for ref in known:
        assert (store.root / ref.path_token).is_file()
    for reader, ref in zip(readers, pinned, strict=True):
        assert (store.root / ref.path_token).is_file()  # pins win over grace
        reader.close()
    assert deleted & {ref.path_token for ref in known} == set()
    assert deleted & {ref.path_token for ref in pinned} == set()
    # Every deletion was genuinely unreferenced, unpinned garbage.
    for token in deleted:
        assert token not in {ref.path_token for ref in known}
        assert token not in {ref.path_token for ref in pinned}


def test_property_hostile_tokens_always_rejected(mod, store) -> None:
    rng = random.Random(_SEED + 3)
    safe = "objects/ab/" + "c" * 40
    cases: list[str] = []
    for _ in range(30):
        style = rng.randrange(4)
        if style == 0:
            cases.append(safe.replace("/", "/../", 1))
        elif style == 1:
            cases.append(rng.choice(["/", "C" + ":/", "//host/"]) + safe)
        elif style == 2:
            cases.append(safe + rng.choice(["/..", "\x00x", "\\x", "/."]))
        else:
            cases.append(safe.replace("ab", "..", 1))
    cases.append("")
    for bad in cases:
        forged = mod.ArtifactRef(
            id="art-hostile" + "x" * 8, path_token=bad, sha256="0" * 64, size=0
        )
        with pytest.raises(mod.UnsafePathError):
            store.open_read(forged)
        with pytest.raises(mod.UnsafePathError):
            store.verify(forged)
