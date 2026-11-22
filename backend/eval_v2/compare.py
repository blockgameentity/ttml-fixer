from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .metrics import classify_row, paired_bootstrap_metric


def _load(path: Path, *, lines: bool = False) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"cannot read prediction file {path}: {error}") from error
    if not isinstance(payload, dict):
        raise SystemExit(f"prediction file {path} must contain a JSON object")
    return payload.get("line_predictions" if lines else "predictions", [])


def _pair_key(row: dict[str, Any], *, lines: bool) -> tuple[Any, Any]:
    return (row.get("track_id"), row.get("line_index" if lines else "word_index"))


def _check_records(rows: list[dict[str, Any]], label: str) -> None:
    """Reject invalid records explicitly instead of aggregating them."""
    counts: dict[str, int] = {}
    for row in rows:
        reason = classify_row(row)
        if reason is not None:
            counts[reason] = counts.get(reason, 0) + 1
    if counts:
        detail = ", ".join(f"{reason}={count}" for reason, count in sorted(counts.items()))
        raise SystemExit(f"prediction file {label} contains invalid records, refusing to aggregate: {detail}")


def _check_duplicate_keys(rows: list[dict[str, Any]], label: str, *, lines: bool) -> None:
    seen: set[tuple[Any, Any]] = set()
    duplicates: list[tuple[Any, Any]] = []
    for row in rows:
        key = _pair_key(row, lines=lines)
        if key in seen:
            duplicates.append(key)
        else:
            seen.add(key)
    if duplicates:
        unique = sorted({repr(key) for key in duplicates})[:10]
        raise SystemExit(f"prediction file {label} contains duplicate record keys: {', '.join(unique)}")


def _paired_rows(a: list[dict[str, Any]], b: list[dict[str, Any]], *, lines: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    for label, rows in (("a", a), ("b", b)):
        _check_duplicate_keys(rows, label, lines=lines)
    b_by_key = {_pair_key(row, lines=lines): row for row in b}
    pairs = [(row, b_by_key[_pair_key(row, lines=lines)]) for row in a if _pair_key(row, lines=lines) in b_by_key]
    if len(pairs) != len(a) or len(pairs) != len(b):
        raise SystemExit("prediction files must contain the same paired row keys")
    return [x for x, _ in pairs], [y for _, y in pairs]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two eval-v2 result files")
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--metric", default="start_abs_error_ms", choices=["start_abs_error_ms", "end_abs_error_ms", "duration_abs_error_ms"])
    parser.add_argument("--lines", action="store_true", help="Compare line_predictions instead of word predictions")
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be >= 1")
    a_rows = _load(args.a, lines=args.lines)
    b_rows = _load(args.b, lines=args.lines)
    _check_records(a_rows, "a")
    _check_records(b_rows, "b")
    a, b = _paired_rows(a_rows, b_rows, lines=args.lines)
    if not a:
        # A comparison with no paired records is unavailable/insufficient:
        # never report success or a zero error estimate.
        print(json.dumps({
            "status": "unavailable",
            "reason": "no_paired_records",
            "samples": 0,
            "paired_rows": 0,
            "unit": "line" if args.lines else "word",
            "metric": args.metric,
            "estimate": None,
            "ci95_low": None,
            "ci95_high": None,
            "p_improvement": None,
        }, indent=2, sort_keys=True, allow_nan=False))
        return 1
    result = paired_bootstrap_metric(a, b, metric=args.metric, samples=args.bootstrap, seed=args.seed)
    result["paired_rows"] = len(a)
    result["unit"] = "line" if args.lines else "word"
    result["status"] = "ok"
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
