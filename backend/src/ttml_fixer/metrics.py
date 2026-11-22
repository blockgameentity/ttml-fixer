"""Low-cardinality, process-local operational counters and histograms.

The snapshot intentionally carries no owner, job, media, or request identifiers.
Persisted queue/storage totals are added by the API endpoint from the durable
stores; these in-memory counters reset on process restart.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any

_COUNTER_NAMES = frozenset(
    {
        "submission_requests_total",
        "poll_requests_total",
        "download_requests_total",
        "feedback_requests_total",
        "cancel_requests_total",
        "result_lookup_requests_total",
        "cache_hits_total",
        "singleflight_joins_total",
        "request_rejections_total",
        "auth_failures_total",
    }
)
_STAGE_NAMES = frozenset(
    {"decode", "download", "align", "asr", "refine", "format", "reconcile", "cache_lookup"}
)
_BUCKETS_S = (0.1, 0.5, 1.0, 5.0, 30.0, 120.0, 600.0)
_lock = threading.Lock()
_counters: Counter[str] = Counter()
_histograms: dict[str, dict[str, Any]] = {}


def increment(name: str, amount: int = 1) -> None:
    """Increment one fixed-name counter; unknown names are ignored."""
    if name not in _COUNTER_NAMES:
        return
    with _lock:
        _counters[name] += max(0, int(amount))


def observe_stage(stage: str, duration_s: float) -> None:
    """Record a bounded stage-duration histogram in seconds."""
    if stage not in _STAGE_NAMES:
        return
    try:
        value = max(0.0, float(duration_s))
    except (TypeError, ValueError, OverflowError):
        return
    if value != value or value == float("inf"):
        return
    name = f"stage_{stage}_duration_seconds"
    with _lock:
        histogram = _histograms.setdefault(
            name,
            {
                "count": 0,
                "sum": 0.0,
                "buckets": {str(bound): 0 for bound in _BUCKETS_S},
                "infinite": 0,
            },
        )
        histogram["count"] += 1
        histogram["sum"] += value
        for bound in _BUCKETS_S:
            if value <= bound:
                histogram["buckets"][str(bound)] += 1
        histogram["infinite"] += 1


def snapshot() -> dict[str, Any]:
    """Return copies of aggregate counters/histograms without labels."""
    with _lock:
        return {
            "counters": {name: int(_counters[name]) for name in sorted(_COUNTER_NAMES)},
            "histograms": {
                name: {
                    "count": int(value["count"]),
                    "sum_seconds": float(value["sum"]),
                    "buckets_le_seconds": dict(value["buckets"]),
                    "infinite": int(value["infinite"]),
                }
                for name, value in sorted(_histograms.items())
            },
        }


def reset_for_tests() -> None:
    """Reset process-local telemetry for isolated tests."""
    with _lock:
        _counters.clear()
        _histograms.clear()
