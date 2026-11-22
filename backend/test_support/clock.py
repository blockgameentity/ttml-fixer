"""Deterministic fake clock and an expiring lease primitive for tests.

``FakeClock`` replaces ``time.monotonic``-style dependencies in code under
test: time only moves when the test says so, so expiry behaviour is exact
rather than "sleep and hope".

``TimedLease`` is a small expiring lease with renewal and **fencing
generation** semantics.  It exists for two reasons:

1. It demonstrates deterministic lease expiry *today*, against a real,
   tested primitive, with a fake clock — the fault-injection case the
   roadmap asks for in R1.
2. It rehearses the contract R2's durable job-store lease (owner checks,
   lease renewal, fencing generations) must satisfy, so later waves can
   port these tests onto the real store.

The GPU stage lease in ``ttml_fixer.services.lease`` deliberately has no
expiry (it is an ``asyncio.Semaphore``); job-lease TTL is R2 work.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

__all__ = [
    "FakeClock",
    "LeaseExpiredError",
    "LeaseHeldError",
    "LeaseInfo",
    "LeaseOwnershipError",
    "TimedLease",
]


class FakeClock:
    """Deterministic, manually advanced clock.

    ``time()`` returns the current fake time; :meth:`advance` moves it
    forward.  A ``sleep(seconds)`` shim is provided so code that calls
    ``time.sleep`` can be redirected here: it just advances the clock and
    never blocks.  Thread-safe.
    """

    def __init__(self, start: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = float(start)

    def time(self) -> float:
        """Current fake time (seconds)."""
        with self._lock:
            return self._now

    # Alias so the clock can stand in for ``time.monotonic`` as well.
    def monotonic(self) -> float:
        return self.time()

    def advance(self, seconds: float) -> float:
        """Move fake time forward by ``seconds`` and return the new time."""
        if seconds < 0:
            raise ValueError("FakeClock cannot go backwards")
        with self._lock:
            self._now += seconds
            return self._now

    def sleep(self, seconds: float) -> None:
        """Drop-in for ``time.sleep``: advances the clock, never blocks."""
        self.advance(seconds)


class LeaseHeldError(RuntimeError):
    """Raised when acquiring a lease that another owner still holds."""


class LeaseExpiredError(RuntimeError):
    """Raised when renewing a lease that has already expired."""


class LeaseOwnershipError(RuntimeError):
    """Raised when renewing/releasing a lease owned by someone else."""


@dataclass(frozen=True)
class LeaseInfo:
    """Snapshot of one lease hold.

    Attributes:
        owner: Opaque owner token (e.g. a job/worker ID).
        generation: Fencing generation; increases on every successful
            acquire, so a stale holder can be detected after takeover.
        acquired_at: Fake-clock time of the acquire.
        expires_at: Fake-clock time the hold expires without renewal.
    """

    owner: str
    generation: int
    acquired_at: float
    expires_at: float


class TimedLease:
    """Expiring lease over one resource, driven by a :class:`FakeClock`.

    Semantics:

    * :meth:`acquire` succeeds when the lease is free or expired; it fails
      with :class:`LeaseHeldError` while a valid hold exists.  Every
      successful acquire bumps the fencing generation — even re-acquiring
      after expiry — so stale holders can never publish under an old
      generation.
    * :meth:`renew` extends ``expires_at`` from *now*; it fails with
      :class:`LeaseOwnershipError` for the wrong owner and
      :class:`LeaseExpiredError` once the hold has lapsed (a lapsed holder
      must re-acquire and gets a new generation).
    * :meth:`release` gives the lease up early; wrong owner raises
      :class:`LeaseOwnershipError`.  Releasing a free or expired lease is a
      no-op.
    * :meth:`current` reports the live hold (``None`` when free/expired)
      without mutating anything.
    """

    def __init__(self, clock: FakeClock, ttl: float) -> None:
        if ttl <= 0:
            raise ValueError(f"lease ttl must be positive, got {ttl}")
        self._clock = clock
        self._ttl = float(ttl)
        self._lock = threading.Lock()
        self._hold: LeaseInfo | None = None

    @property
    def ttl(self) -> float:
        return self._ttl

    def current(self) -> LeaseInfo | None:
        """The live hold at the current fake time, or ``None``."""
        with self._lock:
            return self._live_locked(self._clock.time())

    def acquire(self, owner: str) -> LeaseInfo:
        """Take the lease for ``owner`` or raise :class:`LeaseHeldError`."""
        now = self._clock.time()
        with self._lock:
            hold = self._live_locked(now)
            if hold is not None:
                raise LeaseHeldError(f"lease held by {hold.owner!r}")
            generation = (self._hold.generation if self._hold else 0) + 1
            self._hold = LeaseInfo(
                owner=owner,
                generation=generation,
                acquired_at=now,
                expires_at=now + self._ttl,
            )
            return self._hold

    def renew(self, owner: str) -> LeaseInfo:
        """Extend the hold for ``owner`` from the current fake time."""
        now = self._clock.time()
        with self._lock:
            hold = self._live_locked(now)
            if hold is None:
                raise LeaseExpiredError("lease is not held or already expired")
            if hold.owner != owner:
                raise LeaseOwnershipError(
                    f"lease owned by {hold.owner!r}, not {owner!r}"
                )
            self._hold = LeaseInfo(
                owner=hold.owner,
                generation=hold.generation,
                acquired_at=hold.acquired_at,
                expires_at=now + self._ttl,
            )
            return self._hold

    def release(self, owner: str) -> bool:
        """Release the hold for ``owner``; ``False`` if there was nothing to release.

        Raises :class:`LeaseOwnershipError` if a *live* hold belongs to
        another owner (that is a bug in the caller, not a race to hide).
        """
        now = self._clock.time()
        with self._lock:
            hold = self._live_locked(now)
            if hold is None:
                self._hold = None
                return False
            if hold.owner != owner:
                raise LeaseOwnershipError(
                    f"lease owned by {hold.owner!r}, not {owner!r}"
                )
            self._hold = None
            return True

    def _live_locked(self, now: float) -> LeaseInfo | None:
        if self._hold is not None and now < self._hold.expires_at:
            return self._hold
        return None
