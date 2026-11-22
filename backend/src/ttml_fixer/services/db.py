"""SQLite schema, connection policy, and the bounded database executor.

This module is deliberately **stdlib-only** (roadmap §4.1: ``sqlite3``, WAL,
foreign keys, a busy timeout, short transactions, versioned migrations).  It
must import with the offline test guard armed and never pulls in torch, numpy,
or any model stack.  Large payloads (audio, tensors) never enter these rows:
only opaque artifact references, hashes, and bounded metadata are stored.

Connection policy
-----------------

Every connection is opened with ``journal_mode=WAL``, ``foreign_keys=ON``, a
busy timeout, and ``synchronous=NORMAL``.  A transaction is always short:
:meth:`DatabaseExecutor.run_tx` wraps exactly one callable in one
``BEGIN IMMEDIATE ... COMMIT`` on the executor thread and the callable only
touches SQL — no file IO, downloads, decoding, model loading, or inference may
ever run inside a store transaction (the job-store API is shaped so callers
*cannot* do this: payloads cross the boundary as opaque references).

:class:`DatabaseExecutor` owns **one** dedicated thread and **one**
connection created on that thread (a bounded, serialized policy): writes can
never block an ASGI event loop as long as callers hand work to the executor
(:meth:`DatabaseExecutor.submit` from async code, e.g. via
``asyncio.to_thread`` / ``run_in_executor``) instead of blocking the loop.
The pending queue is bounded; when full, submitters experience backpressure
rather than unbounded memory growth.

Migrations
----------

Schema changes are versioned migrations applied idempotently: each version
is one :class:`Migration` holding a plain function whose body executes fixed,
literal DDL (no dynamic SQL strings, so there is no injection surface at all).
Running :meth:`migrate` twice is a no-op the second time, and a database
created at an older version is upgraded to the same schema as a fresh one.
Concurrent startup races are serialized by ``BEGIN IMMEDIATE`` so two
processes running migrations at once cannot double-apply a step.
"""

from __future__ import annotations

import os
import queue
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TypeVar

__all__ = [
    "BUSY_TIMEOUT_MS",
    "DatabaseExecutor",
    "MIGRATIONS",
    "Migration",
    "SCHEMA_VERSION",
    "connect",
    "migrate",
    "schema_snapshot",
    "transaction",
]

T = TypeVar("T")

#: Current schema version written into ``schema_meta``.
SCHEMA_VERSION = 2

#: Milliseconds a connection waits on a locked database before erroring.
BUSY_TIMEOUT_MS = 5000

#: Bounded retries for connection pragmas under concurrent startup races
#: (``PRAGMA journal_mode`` can return busy without invoking the busy handler).
_CONNECT_PRAGMA_ATTEMPTS = 6

#: Cap on queued executor tasks before submitters experience backpressure.
DEFAULT_MAX_PENDING = 256


@dataclass(frozen=True)
class Migration:
    """One versioned schema step.

    ``apply`` runs inside one transaction and must execute only fixed DDL
    (``CREATE ... IF NOT EXISTS``), which keeps the upgrade idempotent and the
    SQL free of any dynamic construction.
    """

    version: int
    apply: Callable[[sqlite3.Connection], None]


def _apply_v1(conn: sqlite3.Connection) -> None:
    """Durable job-store schema (roadmap §4.1).  Never stores payloads."""
    # Schema bookkeeping (version is written by ``migrate``).
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    # Opaque filesystem artifacts.  ``path_token`` is spool-root relative and
    # never interpreted as a path by this layer.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS artifacts (
            id           TEXT PRIMARY KEY,
            path_token   TEXT NOT NULL UNIQUE,
            sha256       TEXT NOT NULL,
            size_bytes   INTEGER NOT NULL CHECK (size_bytes >= 0),
            kind         TEXT NOT NULL DEFAULT 'input',
            state        TEXT NOT NULL DEFAULT 'registered'
                CHECK (state IN ('registered', 'published', 'sweepable', 'deleted')),
            created_at   REAL NOT NULL,
            published_at REAL,
            expires_at   REAL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_artifacts_state ON artifacts(state)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_artifacts_expires ON artifacts(expires_at)"
    )
    # Compute work: one row per live (scope, work_key) unit.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS work_items (
            id                 TEXT PRIMARY KEY,
            scope              TEXT NOT NULL,
            work_key           TEXT NOT NULL,
            request_key        TEXT NOT NULL,
            phase              TEXT NOT NULL DEFAULT 'pending',
            state              TEXT NOT NULL DEFAULT 'queued'
                CHECK (state IN ('queued', 'claimed', 'running', 'publishing',
                                 'done', 'failed', 'cancelled', 'expired')),
            attempts           INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
            max_attempts       INTEGER NOT NULL DEFAULT 2 CHECK (max_attempts >= 1),
            lease_owner        TEXT,
            lease_expires_at   REAL,
            fencing_generation INTEGER NOT NULL DEFAULT 0 CHECK (fencing_generation >= 0),
            normalized_inputs  TEXT NOT NULL DEFAULT '{}',
            input_artifact_id  TEXT REFERENCES artifacts(id),
            result_artifact_id TEXT REFERENCES artifacts(id),
            result_ref         TEXT,
            error              TEXT,
            terminal_reason    TEXT,
            created_at         REAL NOT NULL,
            updated_at         REAL NOT NULL,
            started_at         REAL,
            finished_at        REAL,
            expires_at         REAL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_work_items_ready ON work_items(state, created_at)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_work_items_lease"
        " ON work_items(state, lease_expires_at)"
    )
    # At most one *live* unit per (scope, work_key): duplicates join the
    # existing row instead of creating parallel work.
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ux_work_items_live"
        " ON work_items(scope, work_key)"
        " WHERE state IN ('queued', 'claimed', 'running', 'publishing')"
    )
    # Client requests, owner-scoped.  Public status strings stay the seven
    # legacy values; richer states live in ``internal_state``.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id                 TEXT PRIMARY KEY,
            owner              TEXT NOT NULL,
            work_id            TEXT REFERENCES work_items(id),
            presentation       TEXT NOT NULL DEFAULT '{}',
            status             TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'downloading', 'transcribing',
                                  'aligning', 'formatting', 'completed', 'failed')),
            internal_state     TEXT NOT NULL DEFAULT 'admitted',
            terminal_reason    TEXT,
            error              TEXT,
            input_artifact_id  TEXT REFERENCES artifacts(id),
            result_artifact_id TEXT REFERENCES artifacts(id),
            created_at         REAL NOT NULL,
            updated_at         REAL NOT NULL,
            started_at         REAL,
            finished_at        REAL,
            expires_at         REAL,
            cancelled_at       REAL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS ix_jobs_owner ON jobs(owner, created_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_jobs_work ON jobs(work_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs(status)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_jobs_expiry ON jobs(expires_at)")
    # Verified result cache metadata; payloads live in artifacts.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_entries (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            scope               TEXT NOT NULL,
            output_key          TEXT NOT NULL,
            schema_fingerprint  TEXT NOT NULL,
            config_fingerprint  TEXT NOT NULL,
            model_fingerprint   TEXT NOT NULL,
            source_identity     TEXT NOT NULL,
            artifact_id         TEXT REFERENCES artifacts(id),
            checksum            TEXT NOT NULL,
            size_bytes          INTEGER NOT NULL CHECK (size_bytes >= 0),
            state               TEXT NOT NULL DEFAULT 'verified'
                CHECK (state IN ('verified', 'untrusted')),
            created_at          REAL NOT NULL,
            accessed_at         REAL NOT NULL,
            expires_at          REAL
        )
        """
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ux_cache_entries_key"
        " ON cache_entries(scope, output_key)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_cache_entries_expiry ON cache_entries(expires_at)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_cache_entries_accessed ON cache_entries(accessed_at)"
    )
    # Single-host worker ownership lock (one inference worker).
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS worker_locks (
            name               TEXT PRIMARY KEY,
            owner              TEXT NOT NULL,
            fencing_generation INTEGER NOT NULL DEFAULT 0,
            acquired_at        REAL NOT NULL,
            heartbeat_at       REAL NOT NULL,
            expires_at         REAL NOT NULL
        )
        """
    )
    # Bounded rate-limit metadata (fixed windows).
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS rate_limits (
            bucket       TEXT PRIMARY KEY,
            window_start REAL NOT NULL,
            count        INTEGER NOT NULL CHECK (count >= 0),
            expires_at   REAL NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_rate_limits_expiry ON rate_limits(expires_at)"
    )


def _apply_v2(conn: sqlite3.Connection) -> None:
    """Fair-scheduling rotation state (roadmap §4.3).

    ``schedule_state`` holds small named key/value rows used by transactional
    schedulers — currently the round-robin claim cursor (``claim_cursor``
    stores the scope served most recently).  Keeping the cursor durable means
    fair ordering survives restarts and worker handover instead of resetting
    to global FIFO on every new claimer.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schedule_state (
            name       TEXT PRIMARY KEY,
            value      TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )


#: Versioned, idempotent migration steps (applied in version order).
MIGRATIONS: tuple[Migration, ...] = (
    Migration(version=1, apply=_apply_v1),
    Migration(version=2, apply=_apply_v2),
)


def connect(path: str | os.PathLike[str]) -> sqlite3.Connection:
    """Open a WAL connection with foreign keys and a busy timeout.

    The connection must only ever be used from the thread that created it
    (``DatabaseExecutor`` guarantees this); the row factory is
    :class:`sqlite3.Row` and the isolation mode is manual so transactions are
    explicit and short.
    """
    conn = sqlite3.connect(
        os.fspath(path),
        timeout=BUSY_TIMEOUT_MS / 1000.0,
        isolation_level=None,  # explicit transactions only
        check_same_thread=True,
    )
    conn.row_factory = sqlite3.Row
    # ``timeout=`` above is the SQLite busy timeout (busy_timeout pragma).
    # ``PRAGMA journal_mode`` may return busy without invoking the busy
    # handler when another process is creating/locking the file at startup,
    # so the setup pragmas get a small bounded retry.
    for attempt in range(_CONNECT_PRAGMA_ATTEMPTS):
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=NORMAL")
            break
        except sqlite3.OperationalError:
            if attempt == _CONNECT_PRAGMA_ATTEMPTS - 1:
                conn.close()
                raise
            time.sleep(0.05 * (attempt + 1))
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[None]:
    """One short ``BEGIN IMMEDIATE ... COMMIT`` (rollback on error)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations idempotently; return the schema version.

    Safe to run on every startup and from concurrent processes: the version
    check and each migration step run inside one ``BEGIN IMMEDIATE``
    transaction, so a racing second process sees the applied version and does
    nothing.  Running twice on the same database is a no-op.
    """
    with transaction(conn):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_meta ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        current = int(row["value"]) if row is not None else 0
        for migration in MIGRATIONS:
            if migration.version <= current:
                continue
            migration.apply(conn)
            current = migration.version
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(current),),
            )
    return current


def schema_snapshot(conn: sqlite3.Connection) -> dict[str, tuple[str, ...]]:
    """Canonical schema shape (name -> normalized SQL) for migration tests."""
    rows = conn.execute(
        "SELECT type, name, sql FROM sqlite_master"
        " WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
    ).fetchall()
    snapshot: dict[str, tuple[str, ...]] = {}
    for row in rows:
        sql = " ".join((row["sql"] or "").split())
        snapshot[f"{row['type']}:{row['name']}"] = (sql,)
    return snapshot


class DatabaseExecutor:
    """Bounded, serialized SQLite access on one dedicated thread.

    Exactly one connection is created *on* the executor thread and used only
    there (SQLite check-safety without pooling surprises).  ``submit`` hands a
    callable over and returns a :class:`~concurrent.futures.Future`; ``run``
    is the blocking convenience for worker-thread callers.  The pending queue
    is bounded (:data:`DEFAULT_MAX_PENDING`), so a stalled database applies
    backpressure instead of growing without bound.  Async callers must not
    call ``run`` on the event loop; use ``submit`` / ``asyncio.to_thread``.
    """

    def __init__(
        self,
        factory: Callable[[], sqlite3.Connection],
        *,
        max_pending: int = DEFAULT_MAX_PENDING,
    ) -> None:
        self._factory = factory
        self._queue: queue.Queue[
            tuple[Callable[[sqlite3.Connection], object], Future[object]] | None
        ] = queue.Queue(maxsize=max(1, max_pending))
        self._closed = False
        self._close_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._loop, name="ttml-fixer-db", daemon=True
        )
        self._thread.start()

    # -- executor API ------------------------------------------------------

    def submit(self, fn: Callable[[sqlite3.Connection], T]) -> Future[T]:
        """Queue ``fn(conn)`` on the database thread; return its future."""
        with self._close_lock:
            if self._closed:
                raise RuntimeError("database executor is closed")
            future: Future[object] = Future()
            self._queue.put((fn, future))
        return future  # type: ignore[return-value]

    def run(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Run ``fn(conn)`` on the database thread and block for its result."""
        return self.submit(fn).result()

    def run_tx(
        self,
        fn: Callable[[sqlite3.Connection], T],
        *,
        commit: bool = True,
    ) -> T:
        """Run ``fn`` inside one short transaction.

        ``commit=False`` rolls back after ``fn`` returns (used for dry-run
        maintenance reports that compute real effects but persist nothing).
        """

        def _task(conn: sqlite3.Connection) -> T:
            conn.execute("BEGIN IMMEDIATE")
            try:
                result = fn(conn)
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT" if commit else "ROLLBACK")
            return result

        return self.run(_task)

    def close(self, *, timeout: float = 10.0) -> None:
        """Stop the thread and close its connection (bounded wait)."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        self._thread.join(timeout=timeout)

    # -- thread body -------------------------------------------------------

    def _loop(self) -> None:
        conn = self._factory()
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                fn, future = item
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(fn(conn))
                    except BaseException as exc:  # noqa: BLE001 - forwarded to caller
                        future.set_exception(exc)
        finally:
            conn.close()
