"""Boundary and confidence metrics for eval-v2.

Aggregation contract (eval-v2 metric semantics):

- Rows are validated before aggregation.  Non-finite values (NaN/±Inf),
  negative timestamps, spans with ``end < start``, and — when a row carries an
  optional ``duration_ms`` — spans outside ``[0, duration_ms]`` are never
  silently aggregated.  They are excluded and counted per reason in the
  additive ``rejected`` report (library-level classification).  Callers that
  require strict acceptance use :func:`classify_row` to reject instead.
- Duplicate record keys ``(track_id, word_index)`` / ``(track_id, line_index)``
  are collapsed to the first occurrence and reported in ``duplicates`` /
  ``duplicate_keys`` — never double-counted.  Rows without a complete record
  key cannot be duplicate-checked and are counted in ``unkeyed``.
- An aggregation with no valid records reports ``available: False`` with
  ``reason: "no_valid_records"`` and ``None`` metric values.  ``None``
  (JSON ``null``) means *unavailable*; a finite ``0.0`` is a genuine zero.
  All outputs are strict JSON: no NaN/Infinity literals.
- Confidence metrics are the probability of a single named event: the
  absolute start error being within an explicit, configurable window
  (default 200 ms).  The event is named by that window
  (``event``/``window_ms`` fields) so within-100-ms and within-200-ms
  probabilities are never mixed under one unnamed number.

All changes are additive over the previous key set except where the previous
output contained NaN, which was never valid strict JSON.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from typing import Any, Iterable

TIMING_FIELDS = ("truth_start_ms", "truth_end_ms", "pred_start_ms", "pred_end_ms")
SPAN_PAIRS = (("truth_start_ms", "truth_end_ms"), ("pred_start_ms", "pred_end_ms"))
REJECTION_REASONS = (
    "not_an_object",
    "missing_field",
    "non_numeric",
    "non_finite",
    "negative_timestamp",
    "end_before_start",
    "out_of_range",
)
CONFIDENCE_REJECTION_REASONS = REJECTION_REASONS + (
    "non_numeric_confidence",
    "non_finite_confidence",
    "out_of_range_confidence",
)
MAX_REPORTED_DUPLICATE_KEYS = 10

#: Named confidence event: |start error| <= window, default window 200 ms.
DEFAULT_CONFIDENCE_WINDOW_MS = 200.0

BOUNDARY_METRIC_FIELDS = (
    "mae_ms", "median_ms", "p75_ms", "p90_ms", "p95_ms", "p99_ms",
    "within_50_pct", "within_100_pct", "within_200_pct", "within_300_pct", "within_500_pct",
    "catastrophic", "catastrophic_rate_pct",
    "signed_mean_ms", "end_mae_ms", "end_median_ms", "end_p90_ms", "end_p95_ms",
    "duration_mae_ms", "mean_boundary_iou",
)


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    values = sorted(values)
    position = (len(values) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return float(values[lo])
    return float(values[lo] + (values[hi] - values[lo]) * (position - lo))


def _parse_timing(row: dict[str, Any]) -> tuple[str | None, dict[str, float]]:
    values: dict[str, float] = {}
    for key in TIMING_FIELDS:
        if key not in row:
            return "missing_field", {}
        value = row[key]
        if isinstance(value, bool):
            return "non_numeric", {}
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "non_numeric", {}
        if not math.isfinite(number):
            return "non_finite", {}
        if number < 0:
            return "negative_timestamp", {}
        values[key] = number
    for start_key, end_key in SPAN_PAIRS:
        if values[end_key] < values[start_key]:
            return "end_before_start", {}
    duration = row.get("duration_ms")
    if duration is not None:
        if isinstance(duration, bool):
            return "non_numeric", {}
        try:
            duration_value = float(duration)
        except (TypeError, ValueError):
            return "non_numeric", {}
        if not math.isfinite(duration_value):
            return "non_finite", {}
        if duration_value < 0:
            return "negative_timestamp", {}
        if any(value > duration_value for value in values.values()):
            return "out_of_range", {}
    return None, values


def classify_row(row: Any) -> str | None:
    """Return the rejection reason for a record row, or ``None`` when valid."""
    if not isinstance(row, dict):
        return "not_an_object"
    reason, _values = _parse_timing(row)
    return reason


def record_key(row: dict[str, Any]) -> tuple[Any, Any, Any] | None:
    """Complete record key, or ``None`` when the row cannot be keyed."""
    track_id = row.get("track_id")
    if track_id is None:
        return None
    if "word_index" in row and isinstance(row["word_index"], int) and not isinstance(row["word_index"], bool):
        return ("word", track_id, row["word_index"])
    if "line_index" in row and isinstance(row["line_index"], int) and not isinstance(row["line_index"], bool):
        return ("line", track_id, row["line_index"])
    return None


def prepare_rows(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Classify and de-duplicate rows before any aggregation.

    Returns the valid rows (first occurrence per record key) and an explicit
    report: totals, per-reason rejection counts, duplicate count/keys, and the
    number of rows that carry no complete record key.
    """
    valid: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    seen: set[tuple[Any, Any, Any]] = set()
    duplicates = 0
    duplicate_keys: list[list[Any]] = []
    unkeyed = 0
    for row in rows:
        reason = classify_row(row)
        if reason is not None:
            rejected[reason] += 1
            continue
        try:
            key = record_key(row)
            already_seen = key is not None and key in seen
        except TypeError:
            key = None
            already_seen = False
        if key is None:
            unkeyed += 1
        elif already_seen:
            duplicates += 1
            if len(duplicate_keys) < MAX_REPORTED_DUPLICATE_KEYS:
                duplicate_keys.append([key[1], key[2]])
            continue
        else:
            seen.add(key)
        valid.append(row)
    report = {
        "received": len(valid) + sum(rejected.values()) + duplicates,
        "used": len(valid),
        "rejected": {reason: rejected.get(reason, 0) for reason in REJECTION_REASONS},
        "duplicates": duplicates,
        "duplicate_keys": duplicate_keys,
        "unkeyed": unkeyed,
    }
    return valid, report


def raw_boundary_rows(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in predictions:
        truth_start = float(row["truth_start_ms"])
        pred_start = float(row["pred_start_ms"])
        truth_end = float(row["truth_end_ms"])
        pred_end = float(row["pred_end_ms"])
        truth_duration = truth_end - truth_start
        pred_duration = pred_end - pred_start
        union = max(truth_end, pred_end) - min(truth_start, pred_start)
        intersection = max(0.0, min(truth_end, pred_end) - max(truth_start, pred_start))
        rows.append({
            **{k: row[k] for k in ("track_id", "word_index", "line_index", "genre", "language", "split") if k in row},
            "start_error_ms": pred_start - truth_start,
            "start_abs_error_ms": abs(pred_start - truth_start),
            "end_error_ms": pred_end - truth_end,
            "end_abs_error_ms": abs(pred_end - truth_end),
            "duration_error_ms": pred_duration - truth_duration,
            "duration_abs_error_ms": abs(pred_duration - truth_duration),
            "boundary_iou": intersection / union if union > 0 else 1.0,
        })
    return rows


def boundary_metrics(predictions: Iterable[dict[str, Any]], *, unit: str = "word") -> dict[str, Any]:
    """Compute central, tail, signed, end, duration, and IoU boundary metrics.

    Invalid rows are excluded and reported; duplicate record keys are counted
    once and reported.  With no valid records the result is explicitly
    unavailable (``available: False``, ``None`` values), never zero error.
    """
    valid, report = prepare_rows(predictions)
    result: dict[str, Any] = {
        f"{unit}s": len(valid),
        f"{unit}s_received": report["received"],
        "available": bool(valid),
        "reason": None if valid else "no_valid_records",
        "rejected": report["rejected"],
        "duplicates": report["duplicates"],
        "duplicate_keys": report["duplicate_keys"],
        "unkeyed": report["unkeyed"],
    }
    if not valid:
        result.update(dict.fromkeys(BOUNDARY_METRIC_FIELDS))
        return result
    raw = raw_boundary_rows(valid)
    starts = [row["start_abs_error_ms"] for row in raw]
    ends = [row["end_abs_error_ms"] for row in raw]
    signed = [row["start_error_ms"] for row in raw]
    duration_errors = [row["duration_abs_error_ms"] for row in raw]
    ious = [row["boundary_iou"] for row in raw]
    result.update({
        "mae_ms": statistics.fmean(starts),
        "median_ms": statistics.median(starts),
        "p75_ms": percentile(starts, .75),
        "p90_ms": percentile(starts, .90),
        "p95_ms": percentile(starts, .95),
        "p99_ms": percentile(starts, .99),
        "within_50_pct": 100 * sum(x <= 50 for x in starts) / len(starts),
        "within_100_pct": 100 * sum(x <= 100 for x in starts) / len(starts),
        "within_200_pct": 100 * sum(x <= 200 for x in starts) / len(starts),
        "within_300_pct": 100 * sum(x <= 300 for x in starts) / len(starts),
        "within_500_pct": 100 * sum(x <= 500 for x in starts) / len(starts),
        "catastrophic": sum(x > 1000 for x in starts),
        "catastrophic_rate_pct": 100 * sum(x > 1000 for x in starts) / len(starts),
        "signed_mean_ms": statistics.fmean(signed),
        "end_mae_ms": statistics.fmean(ends),
        "end_median_ms": statistics.median(ends),
        "end_p90_ms": percentile(ends, .90),
        "end_p95_ms": percentile(ends, .95),
        "duration_mae_ms": statistics.fmean(duration_errors),
        "mean_boundary_iou": statistics.fmean(ious),
    })
    return result


def grouped_metrics(predictions: list[dict[str, Any]], group_key: str, *, unit: str = "word") -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        groups[str(row.get(group_key, "unknown"))].append(row)
    return {group: boundary_metrics(rows, unit=unit) for group, rows in sorted(groups.items())}


def slice_metrics(predictions: list[dict[str, Any]], keys: list[str], *, unit: str = "word") -> dict[str, dict[str, dict[str, Any]]]:
    return {key: grouped_metrics(predictions, key, unit=unit) for key in keys}


def confidence_event_name(window_ms: float) -> str:
    """Name the evaluated event by its window: ``|start error| <= window_ms``."""
    return f"start_abs_error_within_{float(window_ms):g}ms"


def confidence_metrics(
    predictions: Iterable[dict[str, Any]],
    bins: int = 10,
    *,
    window_ms: float = DEFAULT_CONFIDENCE_WINDOW_MS,
) -> dict[str, Any]:
    """Calibration of the named event ``|start error| <= window_ms``.

    ``confidence`` is interpreted as the predicted probability of that single
    event.  The window is explicit (``window_ms``) and part of the event name
    (``event``), so different windows are never mixed under one metric.
    Rows with unusable timing or confidence values are excluded and reported;
    with no usable rows the result is explicitly unavailable.
    """
    if bins < 1:
        raise ValueError("bins must be >= 1")
    window = float(window_ms)
    if not math.isfinite(window) or window < 0:
        raise ValueError("window_ms must be a finite non-negative number")
    valid, report = prepare_rows(predictions)
    rejected: Counter[str] = Counter(report["rejected"])
    usable: list[tuple[dict[str, Any], float]] = []
    for row in valid:
        confidence = row.get("confidence")
        if confidence is None:
            continue
        if isinstance(confidence, bool):
            rejected["non_numeric_confidence"] += 1
            continue
        try:
            value = float(confidence)
        except (TypeError, ValueError):
            rejected["non_numeric_confidence"] += 1
            continue
        if not math.isfinite(value):
            rejected["non_finite_confidence"] += 1
            continue
        if not 0.0 <= value <= 1.0:
            rejected["out_of_range_confidence"] += 1
            continue
        usable.append((row, value))
    result: dict[str, Any] = {
        "words": len(usable),
        "words_received": report["received"],
        "event": confidence_event_name(window),
        "window_ms": window,
        "available": bool(usable),
        "reason": None if usable else ("no_valid_records" if not valid else "no_valid_confidence_records"),
        "rejected": {reason: rejected.get(reason, 0) for reason in CONFIDENCE_REJECTION_REASONS},
        "duplicates": report["duplicates"],
        "duplicate_keys": report["duplicate_keys"],
        "unkeyed": report["unkeyed"],
    }
    if not usable:
        result.update({"ece": None, "brier": None})
        return result
    bucketed: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for row, value in usable:
        bucket = min(bins - 1, max(0, int(value * bins)))
        correct = abs(float(row["pred_start_ms"]) - float(row["truth_start_ms"])) <= window
        bucketed[bucket].append((value, correct))
    ece = 0.0
    brier = 0.0
    for bucket in bucketed:
        if not bucket:
            continue
        confidence = statistics.fmean(value for value, _ in bucket)
        accuracy = statistics.fmean(1.0 if correct else 0.0 for _, correct in bucket)
        ece += len(bucket) / len(usable) * abs(confidence - accuracy)
        brier += len(bucket) / len(usable) * statistics.fmean(
            (value - (1.0 if correct else 0.0)) ** 2 for value, correct in bucket
        )
    result.update({"ece": ece, "brier": brier})
    return result


def paired_bootstrap(
    a: list[float], b: list[float], *, samples: int = 10_000, seed: int = 0
) -> dict[str, float | int]:
    """Track/word-paired bootstrap for the mean improvement ``a - b``."""
    if len(a) != len(b) or not a:
        raise ValueError("paired bootstrap requires equally sized non-empty arrays")
    if samples < 1:
        raise ValueError("paired bootstrap requires samples >= 1")
    left = [float(x) for x in a]
    right = [float(x) for x in b]
    for name, values in (("a", left), ("b", right)):
        if any(not math.isfinite(x) for x in values):
            raise ValueError(f"paired bootstrap values must be finite ({name})")
    rng = random.Random(seed)
    deltas = [x - y for x, y in zip(left, right, strict=True)]
    estimates = []
    for _ in range(samples):
        draw = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        estimates.append(statistics.fmean(draw))
    estimates.sort()
    return {
        "samples": samples,
        "estimate": statistics.fmean(deltas),
        "ci95_low": percentile(estimates, .025),
        "ci95_high": percentile(estimates, .975),
        "p_improvement": sum(x > 0 for x in estimates) / samples,
    }


def paired_bootstrap_metric(
    a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]], *, metric: str = "start_abs_error_ms", samples: int = 10_000, seed: int = 0
) -> dict[str, float | int | str]:
    if len(a_rows) != len(b_rows):
        raise ValueError("paired bootstrap requires same number of rows")
    for name, rows in (("a", a_rows), ("b", b_rows)):
        reasons = Counter(reason for reason in (classify_row(row) for row in rows) if reason is not None)
        if reasons:
            detail = ", ".join(f"{reason}={count}" for reason, count in sorted(reasons.items()))
            raise ValueError(f"paired bootstrap rows must be valid ({name}: {detail})")
    a_raw = raw_boundary_rows(a_rows)
    b_raw = raw_boundary_rows(b_rows)
    result = paired_bootstrap([float(r[metric]) for r in a_raw], [float(r[metric]) for r in b_raw], samples=samples, seed=seed)
    return {"metric": metric, **result}
