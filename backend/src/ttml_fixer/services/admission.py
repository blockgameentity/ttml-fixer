"""Admission control: capacity reservations and structured overload rejections.

Roadmap R3.3 (§4.3: admission, fairness, overload).  This module is the
policy layer between the HTTP routes and the durable stores:

* **Capacity reservations** — a bounded temporary byte reservation taken
  before an upload is spooled (``reserve_upload``).  The reservation is
  released on disconnect, validation failure, timeout
  (``release_expired``), or a failed durable commit; the durable commit
  itself lives in :meth:`ttml_fixer.services.job_store.JobStore.admit_job`
  and is one transaction covering the request row, the input artifact
  reference, and queue admission.
* **Quotas** — per-principal active queued-or-running requests
  (``max_active_per_principal``), global unique queued work
  (``max_queued_work``), and global active subscriber/request metadata
  (``max_subscribers``).  All counts are enforced **atomically inside the
  admission transaction** by ``JobStore.admit_job`` so concurrent racers
  cannot both slip past a bound.  Subscribers joining deduplicated work are
  counted too: deduplication is never a quota bypass.
* **Structured rejections** — typed :class:`AdmissionError` values carry
  ``http_status``, ``code``, a safe ``public_message`` (no paths, secrets,
  or internals), and a ``retry_after_s`` hint surfaced as ``Retry-After``:

  ============================= ==== ==============================
  Rejection                     HTTP code
  ============================= ==== ==============================
  ``PrincipalBusyError``        429  ``principal_quota_exceeded``
  ``QueueFullError``            503  ``queue_full``
  ``SubscriberLimitError``      503  ``subscriber_limit``
  ``ReservationUnavailableError`` 503 ``insufficient_capacity``
  ``PayloadTooLargeError``      413  ``payload_too_large``
  ============================= ==== ==============================

Retry-After values are conservative hints, not completion promises: no real
service history exists yet, so no exact wait time may be advertised.

This module is stdlib-only (it must import with the offline test guard
armed); heavy pipeline/model code is never imported here.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ttml_fixer.services import artifact_store, job_store

__all__ = [
    "CAPACITY_RETRY_AFTER_S",
    "INSUFFICIENT_CAPACITY",
    "PAYLOAD_TOO_LARGE",
    "PER_PRINCIPAL_QUOTA_EXCEEDED",
    "PRINCIPAL_RETRY_AFTER_S",
    "QUEUE_FULL",
    "SUBSCRIBER_LIMIT",
    "UPLOAD_RESERVATION_TTL_S",
    "AdmissionController",
    "AdmissionError",
    "PayloadTooLargeError",
    "PrincipalBusyError",
    "QueueFullError",
    "RequestRateLimitError",
    "ReservationUnavailableError",
    "SubscriberLimitError",
    "TransientDownloadBackoffError",
    "WorkerUnsafeError",
]

#: Stable rejection codes (documented in the backend README).
PER_PRINCIPAL_QUOTA_EXCEEDED = "principal_quota_exceeded"
QUEUE_FULL = "queue_full"
SUBSCRIBER_LIMIT = "subscriber_limit"
INSUFFICIENT_CAPACITY = "insufficient_capacity"
PAYLOAD_TOO_LARGE = "payload_too_large"

#: Conservative Retry-After hints (seconds).  Deliberately not derived from
#: fake-worker throughput; real wait history does not exist yet (§4.3).
PRINCIPAL_RETRY_AFTER_S = 10.0
CAPACITY_RETRY_AFTER_S = 30.0

#: Default lifetime of a temporary upload reservation before it is released
#: as abandoned (client vanished between reservation and spooling).
UPLOAD_RESERVATION_TTL_S = 120.0


class AdmissionError(Exception):
    """A structured, client-safe admission rejection.

    ``public_message`` must never embed paths, secrets, or internal state;
    :meth:`as_response` is the documented JSON body shape
    ``{"detail", "code", "retry_after_s"}`` and the HTTP layer adds the
    ``Retry-After`` header from ``retry_after_s``.
    """

    http_status: int = 503
    code: str = "admission_rejected"
    public_message: str = "The request was rejected by admission control."

    def __init__(
        self,
        public_message: str | None = None,
        *,
        retry_after_s: float | None = None,
    ) -> None:
        self.public_message = public_message or self.public_message
        self.retry_after_s = retry_after_s
        super().__init__(self.public_message)

    def as_response(self) -> dict[str, Any]:
        """The documented JSON error body for this rejection."""
        return {
            "detail": self.public_message,
            "code": self.code,
            "retry_after_s": self.retry_after_s,
        }


class PrincipalBusyError(AdmissionError):
    """Per-principal queued-or-running bound reached (HTTP 429)."""

    http_status = 429
    code = PER_PRINCIPAL_QUOTA_EXCEEDED
    public_message = (
        "Too many queued or running requests for this client; "
        "retry after earlier requests finish."
    )


class QueueFullError(AdmissionError):
    """Global unique queued-work bound reached (HTTP 503)."""

    http_status = 503
    code = QUEUE_FULL
    public_message = "The processing queue is full; retry later."


class SubscriberLimitError(AdmissionError):
    """Global active request/subscriber metadata bound reached (HTTP 503)."""

    http_status = 503
    code = SUBSCRIBER_LIMIT
    public_message = "Too many active requests are being tracked; retry later."


class ReservationUnavailableError(AdmissionError):
    """Spool byte cap or free-space disk reserve would be touched (HTTP 503)."""

    http_status = 503
    code = INSUFFICIENT_CAPACITY
    public_message = "Not enough spool capacity for this upload; retry later."


class PayloadTooLargeError(AdmissionError):
    """The declared/actual upload exceeds the configured byte cap (HTTP 413)."""

    http_status = 413
    code = PAYLOAD_TOO_LARGE
    public_message = "The upload exceeds the maximum allowed size."


class RequestRateLimitError(AdmissionError):
    """A caller exceeded the durable submission request rate limit."""

    http_status = 429
    code = "rate_limit_exceeded"
    public_message = "Too many requests; retry after the rate-limit window resets."


class TransientDownloadBackoffError(AdmissionError):
    """A recent transient search download failure is still in backoff."""

    http_status = 503
    code = "download_backoff"
    public_message = "A media download recently failed; retry after the backoff window."

    def __init__(self, retry_after_s: float) -> None:
        super().__init__(retry_after_s=max(0.0, float(retry_after_s)))


class WorkerUnsafeError(ReservationUnavailableError):
    """A live worker heartbeat reports unsafe memory or disk headroom.

    Deliberately reuses the existing 503 ``insufficient_capacity`` shape
    (same ``code`` as :class:`ReservationUnavailableError`): headroom is a
    capacity rejection, so clients see one documented 503 body plus
    ``Retry-After`` rather than a new error vocabulary.
    """

    http_status = 503
    code = INSUFFICIENT_CAPACITY
    public_message = "The inference worker is low on memory or disk headroom; retry later."


class AdmissionController:
    """Capacity reservations plus atomic quota admission for one deployment.

    Args:
        store: The durable :class:`job_store.JobStore` (quota checks run in
            its admission transaction).
        artifacts: The :class:`artifact_store.ArtifactStore` used for
            temporary upload reservations.  ``None`` disables reservations
            (search submissions need none).
        settings: Resolved :mod:`ttml_fixer.config` settings; ``None``
            resolves them lazily.  Only ``max_active_per_principal``,
            ``max_queued_work``, ``max_subscribers`` and ``max_upload_bytes``
            are read.
        clock: Zero-arg callable returning unix seconds (tests inject a
            fake clock for deterministic reservation expiry).
    """

    def __init__(
        self,
        store: job_store.JobStore,
        artifacts: artifact_store.ArtifactStore | None = None,
        *,
        settings: Any | None = None,
        clock: Callable[[], float] | None = None,
        upload_reservation_ttl_s: float = UPLOAD_RESERVATION_TTL_S,
        principal_retry_after_s: float = PRINCIPAL_RETRY_AFTER_S,
        capacity_retry_after_s: float = CAPACITY_RETRY_AFTER_S,
    ) -> None:
        self._store = store
        self._artifacts = artifacts
        self._settings = settings
        self._time: Callable[[], float] = clock if clock is not None else time.time
        self._upload_reservation_ttl_s = float(upload_reservation_ttl_s)
        self._principal_retry_after_s = float(principal_retry_after_s)
        self._capacity_retry_after_s = float(capacity_retry_after_s)
        # Outstanding temporary reservations and their deadlines.  The
        # artifact store owns the byte accounting; this map only adds the
        # timeout-release policy (§4.3).
        self._reservations: dict[int, tuple[artifact_store.Reservation, float]] = {}

    # -- limits ------------------------------------------------------------

    def _resolved(self) -> Any:
        if self._settings is not None:
            return self._settings
        from ttml_fixer import config  # lazy: stdlib-only, but test-friendly

        self._settings = config.settings()
        return self._settings

    @property
    def max_upload_bytes(self) -> int:
        return int(self._resolved().max_upload_bytes)

    @property
    def max_active_per_principal(self) -> int:
        return int(self._resolved().max_active_per_principal)

    @property
    def max_queued_work(self) -> int:
        return int(self._resolved().max_queued_work)

    @property
    def max_subscribers(self) -> int:
        return int(self._resolved().max_subscribers)

    # -- worker headroom interlock ----------------------------------------

    def require_worker_headroom(self, worker_state: dict[str, Any]) -> None:
        """Reject new work only for a fresh, explicit unsafe worker report.

        Missing/stale/unknown worker state intentionally does not block durable
        enqueueing: a separate worker may still be starting or restarting.
        The caller is responsible for reading only a freshness-validated
        snapshot from :func:`ttml_fixer.config.read_worker_state`.
        """
        state = worker_state.get("state")
        if state in (None, "offline"):
            return  # missing/stale worker never blocks durable enqueue
        # The safety booleans are only meaningful once the worker has
        # actually refreshed them (ready/busy/waiting states); a starting
        # worker may still carry its pre-check defaults.
        safety_checked = state in {"ready", "busy", "waiting_for_models"}
        disk_free = worker_state.get("disk_free_bytes")
        reserve = getattr(self._resolved(), "disk_reserve_bytes", None)
        disk_below_reserve = (
            safety_checked
            and isinstance(disk_free, int)
            and not isinstance(disk_free, bool)
            and reserve is not None
            and disk_free < int(reserve)
        )
        if (
            state == "unsafe"
            or disk_below_reserve
            or safety_checked
            and (
                worker_state.get("memory_safe") is False
                or worker_state.get("disk_safe") is False
            )
        ):
            raise WorkerUnsafeError(retry_after_s=self._capacity_retry_after_s)

    # -- capacity reservations --------------------------------------------

    def reserve_upload(self, nbytes: int) -> artifact_store.Reservation:
        """Take a bounded temporary reservation for an incoming upload.

        The reservation counts against the spool byte cap and the free-space
        disk reserve while the upload is being received and validated.  It
        must be released on disconnect, validation failure, timeout, or a
        failed durable commit; a successful durable commit releases it too,
        because the committed artifact bytes are then counted as real spool
        content instead.

        Raises:
            PayloadTooLargeError: ``nbytes`` exceeds ``max_upload_bytes``.
            ReservationUnavailableError: spool cap or disk reserve would be
                touched.
        """
        nbytes = int(nbytes)
        if nbytes > self.max_upload_bytes:
            raise PayloadTooLargeError()
        if self._artifacts is None:
            raise ReservationUnavailableError()
        self.release_expired()
        try:
            reservation = self._artifacts.reserve(nbytes)
        except artifact_store.SpoolCapacityError:
            raise ReservationUnavailableError(
                "The upload spool is at capacity; retry later."
            ) from None
        except artifact_store.DiskReserveError:
            raise ReservationUnavailableError(
                "Server storage is too full to accept uploads; retry later."
            ) from None
        deadline = float(self._time()) + self._upload_reservation_ttl_s
        self._reservations[id(reservation)] = (reservation, deadline)
        return reservation

    def release(self, reservation: artifact_store.Reservation | None) -> None:
        """Release a reservation (idempotent; safe on ``None``)."""
        if reservation is None:
            return
        self._reservations.pop(id(reservation), None)
        reservation.release()

    def release_expired(self, now: float | None = None) -> int:
        """Release reservations past their deadline; return how many."""
        ts = float(self._time()) if now is None else float(now)
        expired = [
            entry for entry in self._reservations.values() if entry[1] <= ts
        ]
        for reservation, _deadline in expired:
            self.release(reservation)
        return len(expired)

    # -- durable admission -------------------------------------------------

    def admit(
        self,
        *,
        principal: str,
        work_key: str,
        kind: str = "upload",
        request_key: str | None = None,
        presentation: dict | None = None,
        normalized_inputs: dict | None = None,
        input_ref: Any | None = None,
        scope: str | None = None,
        cache_lookup: dict | None = None,
        negative_cache_key: str | None = None,
    ) -> job_store.Admission:
        """Durably admit one request onto (possibly shared) work.

        One transaction covers the request row, the input artifact reference
        (when supplied) and queue admission; the returned
        :class:`job_store.Admission` is the acknowledgement.  Quota checks
        are atomic inside that transaction.

        Raises:
            PrincipalBusyError / QueueFullError / SubscriberLimitError /
            PayloadTooLargeError / ReservationUnavailableError on rejection.
            :class:`job_store.JobStoreError` subclasses (for example
            ``InputArtifactMissing``) propagate unchanged for the caller's
            cleanup path.
        """
        try:
            return self._store.admit_job(
                owner=principal,
                work_key=work_key,
                scope=scope,
                request_key=request_key,
                presentation=presentation,
                normalized_inputs=normalized_inputs,
                input_ref=input_ref,
                cache_lookup=cache_lookup,
                negative_cache_key=negative_cache_key,
                max_active_per_principal=self.max_active_per_principal,
                max_queued_work=self.max_queued_work,
                max_subscribers=self.max_subscribers,
            )
        except job_store.PrincipalQuotaExceeded:
            raise PrincipalBusyError(
                retry_after_s=self._principal_retry_after_s
            ) from None
        except job_store.QueueCapacityExceeded:
            raise QueueFullError(retry_after_s=self._capacity_retry_after_s) from None
        except job_store.SubscriberLimitExceeded:
            raise SubscriberLimitError(
                retry_after_s=self._capacity_retry_after_s
            ) from None
        except job_store.DownloadBackoffError as exc:
            raise TransientDownloadBackoffError(exc.retry_after_s) from None
