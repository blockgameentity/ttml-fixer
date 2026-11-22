"""Crash-safe durable artifact spool (roadmap R2.2-R2.4, section 4.1).

This module owns the *filesystem* side of durable artifacts:

* :meth:`ArtifactStore.put_stream` streams bounded content into a randomized
  private path under the configured spool root, hashing while writing.  The
  temporary file is fsync'd and atomically renamed **before** the returned
  :class:`ArtifactRef` is acknowledged, so an interrupted write can never
  leave a partially-visible artifact — only ``.partial-*`` temp garbage that
  :meth:`ArtifactStore.sweep` reclaims after a grace period.
* Path safety: every stored path is a randomized private token validated
  against traversal (``..``, absolute paths, drive letters, backslashes, NUL)
  and symlink/junction escapes (``resolve()`` + containment check).  Artifact
  ids are opaque and non-guessable.
* Disk accounting: spool bytes (real files on disk) plus in-process bounded
  temporary reservations (:meth:`ArtifactStore.reserve`) are counted against
  the configured spool byte cap; a free-space reserve is checked with the
  real filesystem (:func:`shutil.disk_usage`) before writes.
* :meth:`ArtifactStore.sweep` / :meth:`ArtifactStore.prune` delete only
  unreferenced, unpinned, grace-expired files.  Byte/count caps are enforced
  first; TTL is an age upper bound only.  Short-lived read pins taken by
  :meth:`ArtifactStore.open_read` guarantee a file currently being read is
  never deleted (cross-platform: Windows cannot unlink open files).
* :meth:`ArtifactStore.reconcile` is a pure filesystem-side classification of
  expected refs (supplied by the job store as plain data — this module never
  imports a database layer): missing inputs, corrupt/mismatched checksums
  (corrupt == miss semantics, never trusted), unreferenced files and stale
  temp garbage.

Deliberate decisions (documented contract):

* **No content-addressed deduplication.**  Concurrent puts of identical
  content succeed as *distinct* artifacts with distinct ids and tokens;
  ``sha256`` on the ref lets higher layers deduplicate by content.
* The module is **stdlib-only** and loadable standalone (see
  ``test_support.loader.load_service``) so offline tests can exercise it
  without importing the model stack.  It therefore resolves default caps
  from the canonical environment names (``TTML_FIXER_SPOOL_MAX_BYTES``,
  ``TTML_FIXER_DISK_RESERVE_BYTES``) mirroring ``ttml_fixer.config`` instead
  of importing that module; production code should pass resolved values via
  :meth:`ArtifactStore.from_settings`.
* Reservation accounting is in-process (admission and spooling share the API
  process); the on-disk byte scan is authoritative across processes.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import secrets
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO, Protocol

__all__ = [
    "DEFAULT_DISK_RESERVE_BYTES",
    "DEFAULT_GRACE_S",
    "DEFAULT_SPOOL_MAX_BYTES",
    "ENV_DISK_RESERVE_BYTES",
    "ENV_SPOOL_DIR",
    "ENV_SPOOL_MAX_BYTES",
    "ArtifactError",
    "ArtifactMissingError",
    "ArtifactReader",
    "ArtifactRef",
    "ArtifactStore",
    "ArtifactTooLargeError",
    "ArtifactWriteError",
    "DiskReserveError",
    "DiskUsage",
    "PruneEntry",
    "PruneReport",
    "Reconciliation",
    "Reservation",
    "SpoolCapacityError",
    "SpoolStats",
    "SweepReport",
    "UnsafePathError",
    "default_spool_root",
    "reconcile",
]

GiB = 1024 * 1024 * 1024

#: Unreferenced artifacts younger than this are never reclaimed (crash safety:
#: a file may be about to be registered in the database right after a put).
DEFAULT_GRACE_S = 3600.0
#: Mirrors ``config.Setting("spool_max_bytes", ...)`` defaults.
DEFAULT_SPOOL_MAX_BYTES = 8 * GiB
#: Mirrors ``config.Setting("disk_reserve_bytes", ...)`` defaults.
DEFAULT_DISK_RESERVE_BYTES = 5 * GiB

ENV_SPOOL_MAX_BYTES = "TTML_FIXER_SPOOL_MAX_BYTES"
ENV_DISK_RESERVE_BYTES = "TTML_FIXER_DISK_RESERVE_BYTES"
ENV_SPOOL_DIR = "TTML_FIXER_SPOOL_DIR"

_CHUNK = 1024 * 1024
_TMP_PREFIX = ".partial-"
_OBJECTS_DIR = "objects"
_TMP_DIR = "tmp"
_TOKEN_HEX_LEN = 40


# ---------------------------------------------------------------------------
# Errors (typed, safe to surface)
# ---------------------------------------------------------------------------


class ArtifactError(Exception):
    """Base class for every typed artifact-store failure."""


class UnsafePathError(ArtifactError):
    """A path token tried to escape the spool root or is malformed."""


class ArtifactTooLargeError(ArtifactError):
    """Content exceeded the caller-supplied ``max_bytes`` limit."""


class SpoolCapacityError(ArtifactError):
    """Storing more bytes would exceed the configured spool byte cap."""


class DiskReserveError(ArtifactError):
    """Writing would consume the configured free-space disk reserve."""


class ArtifactWriteError(ArtifactError):
    """An IO failure occurred while spooling; nothing was published."""


class ArtifactMissingError(ArtifactError):
    """The referenced artifact file does not exist (missing input)."""


# ---------------------------------------------------------------------------
# Small value types
# ---------------------------------------------------------------------------


class DiskUsage(Protocol):
    """Shape of :func:`shutil.disk_usage` results (only ``free`` is read)."""

    free: int


@dataclass(frozen=True)
class ArtifactRef:
    """Safe reference to one stored artifact.

    ``path_token`` is a randomized, spool-root-relative private token
    (``objects/<2-hex-shard>/<40-hex-token>``); it is never derived from
    content and must never be interpreted as a caller-supplied path.
    ``kind`` is advisory metadata for the job store (default ``"input"``).
    """

    id: str
    path_token: str
    sha256: str
    size: int
    kind: str = "input"


@dataclass(frozen=True)
class SpoolStats:
    """Current spool footprint (scanned) plus in-process reservations."""

    bytes: int
    count: int
    reserved_bytes: int
    reservations: int


@dataclass(frozen=True)
class SweepReport:
    """Outcome of :meth:`ArtifactStore.sweep`."""

    deleted: tuple[str, ...]
    deleted_bytes: int
    kept_referenced: int
    kept_pinned: int
    errors: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class PruneEntry:
    """One deletion performed by :meth:`ArtifactStore.prune`."""

    path_token: str
    size: int
    reason: str  # "count" | "bytes" | "ttl"


@dataclass(frozen=True)
class PruneReport:
    """Outcome of :meth:`ArtifactStore.prune`; ``deleted`` is deletion order."""

    deleted: tuple[PruneEntry, ...]
    bytes_after: int
    count_after: int
    protected: int
    errors: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Reconciliation:
    """Filesystem-side classification of expected refs (see :func:`reconcile`).

    ``missing`` and ``corrupt`` are explicit terminal-error material for the
    job store: a missing input is a terminal failure, and a corrupt artifact
    is treated as a miss — it is never trusted.  ``unreferenced``/``stale_temp``
    hold path tokens of reclaimable files.
    """

    ok: tuple[ArtifactRef, ...] = ()
    missing: tuple[ArtifactRef, ...] = ()
    corrupt: tuple[ArtifactRef, ...] = ()
    unreferenced: tuple[str, ...] = ()
    stale_temp: tuple[str, ...] = ()


class Reservation:
    """A bounded temporary disk reservation (roadmap R2/R3 admission).

    Counted against the spool byte cap while held.  Idempotent release.
    """

    __slots__ = ("_store", "_nbytes", "_released")

    def __init__(self, store: ArtifactStore, nbytes: int) -> None:
        self._store = store
        self._nbytes = int(nbytes)
        self._released = False

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        """Release the reservation (idempotent)."""
        if not self._released:
            self._released = True
            self._store._forget_reservation(self)

    def __enter__(self) -> Reservation:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


class ArtifactReader:
    """Binary reader that owns one read pin and releases it on ``close()``.

    Context-manager safe: leaving the ``with`` block always releases the pin,
    so pruning can never delete a file that is still being read.
    """

    def __init__(self, handle: BinaryIO, release: Callable[[], None]) -> None:
        self._handle = handle
        self._release = release
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        return self._handle.read(size)

    def readinto(self, buffer: Any) -> int:
        reader = getattr(self._handle, "readinto", None)
        if reader is None:  # pragma: no cover - BinaryIO always has readinto
            raise ArtifactError("underlying handle does not support readinto")
        return reader(buffer)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._handle.close()
            finally:
                self._release()

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> ArtifactReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[bytes]:
        while True:
            chunk = self._handle.read(_CHUNK)
            if not chunk:
                return
            yield chunk

    def __getattr__(self, name: str) -> Any:
        # Delegate everything else (seek, tell, fileno, ...) to the handle.
        return getattr(self._handle, name)


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------


def _validate_token(token: str) -> PurePosixPath:
    """Validate a path token; raise :class:`UnsafePathError` on anything bad.

    Tokens are always generated by this module (hex shards), but every read
    path validates them anyway because refs round-trip through the job store.
    """
    if not isinstance(token, str) or not token:
        raise UnsafePathError("artifact path token must be a non-empty string")
    if "\x00" in token:
        raise UnsafePathError("artifact path token contains a NUL byte")
    if "\\" in token:
        raise UnsafePathError("artifact path token contains a backslash")
    if token.startswith("/") or PureWindowsPath(token).is_absolute():
        raise UnsafePathError("artifact path token must be relative")
    if PureWindowsPath(token).drive:
        raise UnsafePathError("artifact path token must not carry a drive")
    parts = token.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise UnsafePathError("artifact path token contains a path escape")
    return PurePosixPath(*parts)


def _resolve_in(root: Path, token: str) -> Path:
    """Return the contained real path for ``token`` under ``root``.

    Follows symlinks (``resolve``) and verifies containment, so a symlink or
    junction planted inside the spool cannot redirect reads/writes outside.
    """
    pure = _validate_token(token)
    root_resolved = root.resolve()
    candidate = root.joinpath(*pure.parts)
    resolved = Path(os.path.normpath(candidate)).resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise UnsafePathError("artifact path escapes the spool root")
    return resolved


def default_spool_root(env: dict[str, str] | None = None) -> Path:
    """Default spool root: ``TTML_FIXER_SPOOL_DIR`` or the state-dir default."""
    environ = os.environ if env is None else env
    raw = environ.get(ENV_SPOOL_DIR)
    if raw is not None and raw.strip():
        return Path(raw.strip()).expanduser()
    return Path.home() / ".cache" / "ttml-fixer" / "state" / "spool"


def _resolve_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip(), 10)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a valid integer") from exc


def _iter_chunks(source: Any) -> Iterator[bytes]:
    """Yield bytes chunks from a file-like object, bytes, or bytes iterable."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        yield bytes(source)
        return
    read = getattr(source, "read", None)
    if callable(read):
        while True:
            chunk = read(_CHUNK)
            if not chunk:
                return
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError("put_stream source must yield bytes")
            yield bytes(chunk)
        return
    if isinstance(source, Iterable):
        for chunk in source:
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError("put_stream source must yield bytes")
            if chunk:
                yield bytes(chunk)
        return
    raise TypeError("put_stream source must be bytes, a file, or an iterable")


def _hash_file(path: Path) -> tuple[str, int]:
    """Return ``(sha256, size)`` for a file, streaming in chunks."""
    hasher = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            hasher.update(chunk)
            size += len(chunk)
    return hasher.hexdigest(), size


def _fsync_dir(path: Path) -> None:
    """Best-effort directory fsync (no-op where the platform disallows it)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _new_token() -> str:
    token = secrets.token_hex(_TOKEN_HEX_LEN // 2)
    return f"{_OBJECTS_DIR}/{token[:2]}/{token}"


def _new_id() -> str:
    return "art-" + secrets.token_urlsafe(18)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class ArtifactStore:
    """Crash-safe artifact spool rooted at a private directory.

    Args:
        root: Spool root directory (created with private permissions).
        spool_max_bytes: Byte cap for all spooled files + reservations.
            Defaults to ``TTML_FIXER_SPOOL_MAX_BYTES`` / 8 GiB.
        disk_reserve_bytes: Free space that must never be consumed.
            Defaults to ``TTML_FIXER_DISK_RESERVE_BYTES`` / 5 GiB.
        grace_s: Default reclaim grace for unreferenced files.
        disk_usage_fn: Injectable ``shutil.disk_usage``-alike (tests).
        clock: Injectable ``time.time``-alike for default ``now`` (tests).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        spool_max_bytes: int | None = None,
        disk_reserve_bytes: int | None = None,
        grace_s: float = DEFAULT_GRACE_S,
        disk_usage_fn: Callable[[Path], DiskUsage] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._root = Path(root).expanduser()
        self._objects_dir = self._root / _OBJECTS_DIR
        self._tmp_dir = self._root / _TMP_DIR
        self._spool_max_bytes = (
            _resolve_int_env(ENV_SPOOL_MAX_BYTES, DEFAULT_SPOOL_MAX_BYTES)
            if spool_max_bytes is None
            else int(spool_max_bytes)
        )
        self._disk_reserve_bytes = (
            _resolve_int_env(ENV_DISK_RESERVE_BYTES, DEFAULT_DISK_RESERVE_BYTES)
            if disk_reserve_bytes is None
            else int(disk_reserve_bytes)
        )
        if self._spool_max_bytes < 0 or self._disk_reserve_bytes < 0:
            raise ValueError("spool caps must be non-negative")
        self._grace_s = float(grace_s)
        self._disk_usage = disk_usage_fn if disk_usage_fn is not None else shutil.disk_usage
        self._clock = clock if clock is not None else time.time
        self._lock = threading.RLock()
        self._pins: dict[str, int] = {}
        self._reservations: dict[int, Reservation] = {}
        self._root.mkdir(parents=True, exist_ok=True)
        self._objects_dir.mkdir(parents=True, exist_ok=True)
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self._root, 0o700)

    # -- factory ----------------------------------------------------------

    @classmethod
    def from_settings(
        cls,
        root: str | Path | None,
        settings: Any,
        *,
        grace_s: float = DEFAULT_GRACE_S,
    ) -> ArtifactStore:
        """Build a store from resolved ``ttml_fixer.config`` settings.

        Duck-typed: ``settings`` needs ``spool_max_bytes`` and
        ``disk_reserve_bytes``; ``spool_dir`` is used when ``root`` is None.
        """
        if root is not None:
            resolved_root: str | Path = root
        else:
            spool_dir = getattr(settings, "spool_dir", None)
            resolved_root = Path(spool_dir) if spool_dir else default_spool_root()
        return cls(
            resolved_root,
            spool_max_bytes=settings.spool_max_bytes,
            disk_reserve_bytes=settings.disk_reserve_bytes,
            grace_s=grace_s,
        )

    # -- introspection ----------------------------------------------------

    @property
    def root(self) -> Path:
        return self._root

    def stats(self) -> SpoolStats:
        """Scanned byte/count footprint plus in-process reservations."""
        entries = self._scan()
        total = sum(entry[1] for entry in entries)
        with self._lock:
            reserved = sum(res.nbytes for res in self._reservations.values())
            count_res = len(self._reservations)
        return SpoolStats(
            bytes=total,
            count=len(entries),
            reserved_bytes=reserved,
            reservations=count_res,
        )

    # -- reservations -----------------------------------------------------

    def reserve(self, nbytes: int) -> Reservation:
        """Take a bounded temporary reservation counted against the caps.

        Raises :class:`SpoolCapacityError` when the spool byte cap would be
        exceeded and :class:`DiskReserveError` when the free-space reserve
        would be touched (checked on the real filesystem).
        """
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError("reservation size must be non-negative")
        self._check_disk_reserve(nbytes)
        with self._lock:
            reserved = sum(res.nbytes for res in self._reservations.values())
            used = self._scan_bytes()
            if used + reserved + nbytes > self._spool_max_bytes:
                raise SpoolCapacityError(
                    "spool byte cap exceeded: "
                    f"used {used} + reserved {reserved} + requested {nbytes} "
                    f"> cap {self._spool_max_bytes}"
                )
            reservation = Reservation(self, nbytes)
            self._reservations[id(reservation)] = reservation
            return reservation

    def release(self, reservation: Reservation) -> None:
        """Release a reservation (idempotent)."""
        reservation.release()

    def _forget_reservation(self, reservation: Reservation) -> None:
        with self._lock:
            self._reservations.pop(id(reservation), None)

    # -- writes -----------------------------------------------------------

    def put_stream(self, source: Any, max_bytes: int | None = None) -> ArtifactRef:
        """Spool ``source`` into a new private artifact and return its ref.

        Streams with a hard byte limit (``max_bytes``), hashing while
        writing.  The ref is returned only after the file is fsync'd and
        atomically renamed into the spool root — a crash before that point
        leaves only ``.partial-*`` temp garbage, never a visible artifact.

        Raises:
            ArtifactTooLargeError: Content exceeded ``max_bytes``.
            SpoolCapacityError: Spool byte cap would be exceeded.
            DiskReserveError: Free-space reserve would be touched.
            ArtifactWriteError: IO failure; nothing was published.
        """
        if max_bytes is not None:
            max_bytes = int(max_bytes)
            if max_bytes < 0:
                raise ValueError("max_bytes must be non-negative")
        tmp_path: Path | None = None
        try:
            self._check_disk_reserve(max_bytes or 0)
            if max_bytes is not None:
                self._check_write_cap(max_bytes)
            fd, tmp_name = tempfile.mkstemp(prefix=_TMP_PREFIX, dir=self._tmp_dir)
            tmp_path = Path(tmp_name)
            hasher = hashlib.sha256()
            written = 0
            with os.fdopen(fd, "wb") as handle:
                for chunk in _iter_chunks(source):
                    if max_bytes is not None and written + len(chunk) > max_bytes:
                        raise ArtifactTooLargeError(f"artifact exceeds max_bytes={max_bytes}")
                    with self._lock:
                        self._check_write_cap(len(chunk))
                        handle.write(chunk)
                        # Flush so the on-disk size (seen by the cap scan)
                        # always tracks the bytes accepted so far.
                        handle.flush()
                    hasher.update(chunk)
                    written += len(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            token = _new_token()
            final = _resolve_in(self._root, token)
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp_path, final)
            tmp_path = None
            _fsync_dir(final.parent)
            _fsync_dir(self._root)
            return ArtifactRef(
                id=_new_id(),
                path_token=token,
                sha256=hasher.hexdigest(),
                size=written,
            )
        except OSError as exc:
            raise ArtifactWriteError(f"artifact spool write failed: {exc}") from exc
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()

    def _check_write_cap(self, nbytes: int) -> None:
        """Enforce the spool cap for incoming bytes (caller holds the lock).

        ``_scan_bytes`` already counts this write's own temp-file growth, so
        incoming bytes are added once — no reservation double-counting.
        """
        reserved = sum(res.nbytes for res in self._reservations.values())
        used = self._scan_bytes()
        if used + reserved + nbytes > self._spool_max_bytes:
            raise SpoolCapacityError(
                "spool byte cap exceeded: "
                f"used {used} + reserved {reserved} + requested {nbytes} "
                f"> cap {self._spool_max_bytes}"
            )

    def _check_disk_reserve(self, extra: int) -> None:
        """Free-space check on the real filesystem before writing."""
        usage = self._disk_usage(self._root)
        if usage.free - extra < self._disk_reserve_bytes:
            raise DiskReserveError(
                f"free space {usage.free} - needed {extra} would touch the "
                f"disk reserve {self._disk_reserve_bytes}"
            )

    # -- reads ------------------------------------------------------------

    def open_read(self, ref: ArtifactRef, pin: bool = True) -> BinaryIO | ArtifactReader:
        """Open an artifact for reading.

        With ``pin=True`` (default) a read pin is held until the returned
        reader is closed, so sweep/prune can never delete the file while it is
        being read.  The returned object is a context manager that releases
        its own pin on exit; pins are counted per open reader and there is no
        store-level release, so one holder can never free another's reader.
        """
        token = self._ref_token(ref)
        path = _resolve_in(self._root, token)
        if pin:
            with self._lock:
                self._pins[token] = self._pins.get(token, 0) + 1
        try:
            handle: BinaryIO = open(path, "rb")  # noqa: SIM115 - caller owns the handle
        except FileNotFoundError as exc:
            if pin:
                self._unpin(token)
            raise ArtifactMissingError(f"artifact {ref.id} is missing") from exc
        except OSError as exc:
            if pin:
                self._unpin(token)
            raise ArtifactMissingError(f"artifact {ref.id} is unreadable: {exc}") from exc
        try:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise UnsafePathError("artifact path is not a regular file")
        except BaseException:
            handle.close()
            if pin:
                self._unpin(token)
            raise
        if pin:
            return ArtifactReader(handle, lambda: self._unpin(token))
        return handle

    def _unpin(self, token: str) -> None:
        with self._lock:
            count = self._pins.get(token, 0)
            if count <= 1:
                self._pins.pop(token, None)
            else:
                self._pins[token] = count - 1

    def verify(self, ref: ArtifactRef) -> bool:
        """Re-check the artifact checksum and size.

        Returns ``False`` for missing or corrupt artifacts — corrupt data is
        treated as a miss and never trusted.  Only an unsafe path token is a
        hard error (:class:`UnsafePathError`).
        """
        token = self._ref_token(ref)
        path = _resolve_in(self._root, token)
        try:
            digest, size = _hash_file(path)
        except OSError:
            return False
        return size == ref.size and digest == ref.sha256

    # -- reclamation ------------------------------------------------------

    def sweep(
        self,
        known_refs: Iterable[ArtifactRef | str],
        grace_s: float | None = None,
        now: float | None = None,
    ) -> SweepReport:
        """Delete unreferenced, unpinned artifacts older than ``grace_s``.

        ``known_refs`` is plain data supplied by the caller (the job store):
        :class:`ArtifactRef` objects or bare path-token strings.  Matching is
        by ``path_token``.  Files younger than the grace period are kept (a
        crash between file creation and database commit must leave only
        reclaimable garbage, and a fresh file may be about to be registered).
        Pinned (currently read) files are never deleted.  Temp leftovers from
        interrupted puts are reclaimed under the same grace rule.
        """
        grace = self._grace_s if grace_s is None else float(grace_s)
        moment = self._clock() if now is None else float(now)
        known = self._known_tokens(known_refs)
        deleted: list[str] = []
        deleted_bytes = 0
        kept_referenced = 0
        kept_pinned = 0
        errors: list[tuple[str, str]] = []
        for token, size, mtime, _regular in self._scan():
            if token in known:
                kept_referenced += 1
                continue
            if self._is_pinned(token):
                kept_pinned += 1
                continue
            if moment - mtime < grace:
                continue
            try:
                (self._root / Path(PurePosixPath(token))).unlink()
            except OSError as exc:
                errors.append((token, str(exc)))
                continue
            deleted.append(token)
            deleted_bytes += size
        return SweepReport(
            deleted=tuple(deleted),
            deleted_bytes=deleted_bytes,
            kept_referenced=kept_referenced,
            kept_pinned=kept_pinned,
            errors=tuple(errors),
        )

    def prune(
        self,
        count_cap: int | None = None,
        byte_cap: int | None = None,
        ttl_s: float | None = None,
        *,
        known_refs: Iterable[ArtifactRef | str] = (),
        now: float | None = None,
    ) -> PruneReport:
        """Enforce byte/count caps FIRST, then TTL as an age upper bound.

        Referenced (``known_refs``) and pinned artifacts are never deleted;
        if the caps cannot be met without them the report simply stays over
        budget (``bytes_after``/``count_after``).  Eviction inside each phase
        is oldest-first by mtime.
        """
        moment = self._clock() if now is None else float(now)
        known = self._known_tokens(known_refs)
        entries = self._scan()  # (token, size, mtime, regular)
        protected = {
            token
            for token, _size, _mtime, _regular in entries
            if token in known or self._is_pinned(token)
        }
        candidates = sorted(
            (entry for entry in entries if entry[0] not in protected),
            key=lambda entry: entry[2],
        )
        deleted: list[PruneEntry] = []
        errors: list[tuple[str, str]] = []
        live: dict[str, tuple[str, int, float, bool]] = {entry[0]: entry for entry in entries}
        count = len(entries)
        total = sum(entry[1] for entry in entries)

        def _delete(entry: tuple[str, int, float, bool], reason: str) -> bool:
            nonlocal count, total
            token, size, _mtime, _regular = entry
            try:
                (self._root / Path(PurePosixPath(token))).unlink()
            except OSError as exc:
                errors.append((token, str(exc)))
                return False
            deleted.append(PruneEntry(path_token=token, size=size, reason=reason))
            count -= 1
            total -= size
            return True

        # Phase 1: byte/count caps first.
        index = 0
        while index < len(candidates):
            over_count = count_cap is not None and count > count_cap
            over_bytes = byte_cap is not None and total > byte_cap
            if not over_count and not over_bytes:
                break
            entry = candidates[index]
            index += 1
            reason = "count" if over_count else "bytes"
            if _delete(entry, reason):
                live.pop(entry[0], None)

        # Phase 2: TTL is only an upper bound on age.
        if ttl_s is not None:
            for entry in candidates[index:]:
                token, _size, mtime, _regular = entry
                if token not in live:
                    continue
                if moment - mtime > float(ttl_s):
                    _delete(entry, "ttl")

        return PruneReport(
            deleted=tuple(deleted),
            bytes_after=total,
            count_after=count,
            protected=len(protected),
            errors=tuple(errors),
        )

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _known_tokens(known_refs: Iterable[ArtifactRef | str]) -> set[str]:
        tokens: set[str] = set()
        for item in known_refs:
            if isinstance(item, ArtifactRef):
                tokens.add(item.path_token)
            elif isinstance(item, str):
                tokens.add(item)
            else:
                raise TypeError("known_refs items must be ArtifactRef or str")
        return tokens

    def _is_pinned(self, token: str) -> bool:
        with self._lock:
            return self._pins.get(token, 0) > 0

    def _ref_token(self, ref: ArtifactRef) -> str:
        if not isinstance(ref, ArtifactRef):
            raise UnsafePathError("artifact reference must be an ArtifactRef")
        return ref.path_token

    def _scan(self) -> list[tuple[str, int, float, bool]]:
        """Return ``(path_token, size, mtime, is_regular)`` for spooled files."""
        return _scan_tree(self._root)

    def _scan_bytes(self) -> int:
        return sum(entry[1] for entry in self._scan())

    # -- reconciliation entry point ---------------------------------------

    @classmethod
    def reconcile(cls, root: str | Path, expected_refs: Iterable[ArtifactRef]) -> Reconciliation:
        """Classmethod entry point for the pure :func:`reconcile` helper."""
        return reconcile(root, expected_refs)


def _scan_tree(root: Path) -> list[tuple[str, int, float, bool]]:
    """Return ``(path_token, size, mtime, is_regular)`` for spooled files.

    Symlinked directories are listed as non-regular entries (never followed),
    so a planted link is visible to sweep/reconcile as reclaimable garbage.
    """
    entries: list[tuple[str, int, float, bool]] = []
    for base in (root / _OBJECTS_DIR, root / _TMP_DIR):
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            names = list(filenames)
            for name in list(dirnames):
                if os.path.islink(Path(dirpath) / name):
                    names.append(name)
            for name in names:
                path = Path(dirpath) / name
                try:
                    info = os.lstat(path)
                except OSError:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    continue
                token = path.relative_to(root).as_posix()
                regular = stat.S_ISREG(info.st_mode)
                size = info.st_size if regular else 0
                entries.append((token, size, info.st_mtime, regular))
    return entries


# ---------------------------------------------------------------------------
# Reconciliation (pure; never imports the job store)
# ---------------------------------------------------------------------------


def reconcile(root: str | Path, expected_refs: Iterable[ArtifactRef]) -> Reconciliation:
    """Classify expected refs against the filesystem under ``root``.

    Pure function over plain ref data (the job store supplies refs as data;
    this module never imports a database layer):

    * ``ok`` — present with matching checksum and size;
    * ``missing`` — no file (explicit terminal-error material);
    * ``corrupt`` — present but sha256/size mismatch, or an unsafe token;
      corrupt is miss semantics and must never be trusted;
    * ``unreferenced`` — stored files not covered by ``expected_refs``;
    * ``stale_temp`` — ``.partial-*`` leftovers from interrupted puts.
    """
    base = Path(root).expanduser()
    ok: list[ArtifactRef] = []
    missing: list[ArtifactRef] = []
    corrupt: list[ArtifactRef] = []
    expected_tokens: set[str] = set()
    for ref in expected_refs:
        if not isinstance(ref, ArtifactRef):
            raise TypeError("expected_refs items must be ArtifactRef")
        expected_tokens.add(ref.path_token)
        try:
            path = _resolve_in(base, ref.path_token)
        except UnsafePathError:
            corrupt.append(ref)
            continue
        try:
            info = os.lstat(path)
        except OSError:
            missing.append(ref)
            continue
        if not stat.S_ISREG(info.st_mode):
            corrupt.append(ref)
            continue
        try:
            digest, size = _hash_file(path)
        except OSError:
            corrupt.append(ref)
            continue
        if size == ref.size and digest == ref.sha256:
            ok.append(ref)
        else:
            corrupt.append(ref)

    unreferenced: list[str] = []
    stale_temp: list[str] = []
    for token, _size, _mtime, _regular in _scan_tree(base):
        if token.startswith(f"{_TMP_DIR}/"):
            stale_temp.append(token)
        elif token not in expected_tokens:
            unreferenced.append(token)
    return Reconciliation(
        ok=tuple(ok),
        missing=tuple(missing),
        corrupt=tuple(corrupt),
        unreferenced=tuple(sorted(unreferenced)),
        stale_temp=tuple(sorted(stale_temp)),
    )
