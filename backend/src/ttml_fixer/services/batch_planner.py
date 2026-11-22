"""Deterministic, order-preserving planning for bounded model batches.

The planner deliberately knows nothing about audio/model packages.  Callers
supply sample counts and text-token costs, then use the returned original item
indices to build a model request.  An input that cannot fit by itself is a
:class:`BatchItemRejected`; callers must explicitly split it using trusted
boundaries or surface that rejection rather than silently overrun a budget.
"""

from __future__ import annotations

import errno
import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


class BatchRejectionReason(str, Enum):
    """Why one indivisible input cannot fit in a configured batch."""

    ITEM_DURATION = "item_duration"
    TOTAL_DURATION = "total_duration"
    PADDED_SIZE = "padded_size"
    TOKENS = "tokens"


class BatchPlanningError(ValueError):
    """Invalid planner input or batch limits."""


class BatchItemRejected(BatchPlanningError):
    """One item exceeds a single-item limit and requires a safe split/reject."""

    def __init__(
        self,
        index: int,
        reason: BatchRejectionReason,
        requested: float | int,
        limit: float | int,
    ) -> None:
        self.index = index
        self.reason = reason
        self.requested = requested
        self.limit = limit
        self.requires_split = True
        super().__init__(
            f"batch item {index} requires a trusted split: {reason.value} "
            f"{requested} exceeds limit {limit}"
        )


@dataclass(frozen=True)
class BatchItem:
    """One input's stable caller-owned identity and resource costs."""

    index: int
    samples: int
    tokens: int = 0


@dataclass(frozen=True)
class BatchLimits:
    """Hard per-item and aggregate limits for one model call."""

    max_items: int
    max_item_seconds: float
    max_total_seconds: float
    max_padded_samples: int
    max_tokens: int

    def __post_init__(self) -> None:
        for name in ("max_items", "max_padded_samples", "max_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise BatchPlanningError(f"{name} must be a positive integer")
        for name in ("max_item_seconds", "max_total_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise BatchPlanningError(f"{name} must be a finite positive number")
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise BatchPlanningError(f"{name} must be a finite positive number")


@dataclass(frozen=True)
class BatchPlan:
    """A bounded contiguous batch, retaining original items and their order."""

    items: tuple[BatchItem, ...]
    sample_rate: int
    total_samples: int
    padded_samples: int
    total_tokens: int

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(item.index for item in self.items)

    @property
    def total_seconds(self) -> float:
        return self.total_samples / self.sample_rate

    @property
    def longest_samples(self) -> int:
        return max((item.samples for item in self.items), default=0)


def plan_batches(
    items: Iterable[BatchItem],
    *,
    sample_rate: int,
    limits: BatchLimits,
) -> tuple[BatchPlan, ...]:
    """Greedily group adjacent items without reordering or exceeding any cap.

    ``padded_samples`` is exactly ``item_count * longest_samples``.  Duration
    and summed-duration tests use sample counts (integer arithmetic after
    converting configured seconds to a floor sample ceiling), so planning is
    deterministic at sample boundaries.
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 1:
        raise BatchPlanningError("sample_rate must be a positive integer")
    max_item_samples = math.floor(float(limits.max_item_seconds) * sample_rate)
    max_total_samples = math.floor(float(limits.max_total_seconds) * sample_rate)
    if max_item_samples < 1 or max_total_samples < 1:
        raise BatchPlanningError("duration limits must allow at least one sample")

    source = tuple(items)
    seen: set[int] = set()
    for item in source:
        if not isinstance(item, BatchItem):
            raise BatchPlanningError("items must contain BatchItem values")
        if isinstance(item.index, bool) or not isinstance(item.index, int):
            raise BatchPlanningError("item indices must be integers")
        if item.index in seen:
            raise BatchPlanningError(f"duplicate item index {item.index}")
        seen.add(item.index)
        if isinstance(item.samples, bool) or not isinstance(item.samples, int) or item.samples < 0:
            raise BatchPlanningError(f"item {item.index} samples must be a non-negative integer")
        if isinstance(item.tokens, bool) or not isinstance(item.tokens, int) or item.tokens < 0:
            raise BatchPlanningError(f"item {item.index} tokens must be a non-negative integer")
        if item.samples > max_item_samples:
            raise BatchItemRejected(
                item.index,
                BatchRejectionReason.ITEM_DURATION,
                item.samples / sample_rate,
                limits.max_item_seconds,
            )
        if item.samples > max_total_samples:
            raise BatchItemRejected(
                item.index,
                BatchRejectionReason.TOTAL_DURATION,
                item.samples / sample_rate,
                limits.max_total_seconds,
            )
        if item.samples > limits.max_padded_samples:
            raise BatchItemRejected(
                item.index,
                BatchRejectionReason.PADDED_SIZE,
                item.samples,
                limits.max_padded_samples,
            )
        if item.tokens > limits.max_tokens:
            raise BatchItemRejected(
                item.index,
                BatchRejectionReason.TOKENS,
                item.tokens,
                limits.max_tokens,
            )

    plans: list[BatchPlan] = []
    current: list[BatchItem] = []
    total_samples = 0
    total_tokens = 0

    def flush() -> None:
        nonlocal current, total_samples, total_tokens
        if current:
            longest = max(item.samples for item in current)
            plans.append(
                BatchPlan(
                    items=tuple(current),
                    sample_rate=sample_rate,
                    total_samples=total_samples,
                    padded_samples=len(current) * longest,
                    total_tokens=total_tokens,
                )
            )
        current = []
        total_samples = 0
        total_tokens = 0

    for item in source:
        proposed = [*current, item]
        proposed_total = total_samples + item.samples
        proposed_tokens = total_tokens + item.tokens
        proposed_padded = len(proposed) * max(entry.samples for entry in proposed)
        fits = (
            len(proposed) <= limits.max_items
            and proposed_total <= max_total_samples
            and proposed_padded <= limits.max_padded_samples
            and proposed_tokens <= limits.max_tokens
        )
        if current and not fits:
            flush()
            proposed = [item]
            proposed_total = item.samples
            proposed_tokens = item.tokens
            proposed_padded = item.samples
            fits = (
                proposed_total <= max_total_samples
                and proposed_padded <= limits.max_padded_samples
                and proposed_tokens <= limits.max_tokens
            )
        if not fits:  # defensive: individual validation above should catch it
            reason = (
                BatchRejectionReason.PADDED_SIZE
                if proposed_padded > limits.max_padded_samples
                else BatchRejectionReason.TOKENS
                if proposed_tokens > limits.max_tokens
                else BatchRejectionReason.TOTAL_DURATION
            )
            limit = (
                limits.max_padded_samples
                if reason is BatchRejectionReason.PADDED_SIZE
                else limits.max_tokens
                if reason is BatchRejectionReason.TOKENS
                else limits.max_total_seconds
            )
            raise BatchItemRejected(item.index, reason, proposed_padded, limit)
        current.append(item)
        total_samples = proposed_total
        total_tokens = proposed_tokens
    flush()
    return tuple(plans)


def is_resource_failure(error: BaseException) -> bool:
    """Classify only recognizable allocation/resource exhaustion failures.

    Arbitrary ``RuntimeError``/``ValueError`` exceptions are not retryable.
    The checks are intentionally stdlib-only so tests and the planner do not
    import torch or any model stack.
    """
    if isinstance(error, MemoryError):
        return True
    if isinstance(error, OSError) and error.errno == errno.ENOMEM:
        return True
    name = type(error).__name__.casefold()
    if name in {"outofmemoryerror", "resourceexhaustederror", "allocationerror"}:
        return True
    message = str(error).casefold()
    if "out of memory" in message and ("cuda" in message or "cublas" in message):
        return True
    return any(
        marker in message
        for marker in (
            "cuda out of memory",
            "cublas_status_alloc_failed",
            "defaultcpuallocator: not enough memory",
            "not enough memory",
            "cannot allocate memory",
            "can't allocate memory",
            "failed to allocate memory",
            "resource exhausted",
        )
    )


def split_for_retry(items: tuple[BatchItem, ...]) -> tuple[tuple[BatchItem, ...], ...]:
    """Split a failed multi-item batch into stable contiguous halves."""
    if len(items) <= 1:
        return (items,)
    middle = len(items) // 2
    return items[:middle], items[middle:]


__all__ = [
    "BatchItem",
    "BatchItemRejected",
    "BatchLimits",
    "BatchPlan",
    "BatchPlanningError",
    "BatchRejectionReason",
    "is_resource_failure",
    "plan_batches",
    "split_for_retry",
]
