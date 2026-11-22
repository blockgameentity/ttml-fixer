from __future__ import annotations

import argparse
import json
import math
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .contracts import manifest_lock
from .environment import capture_environment, hash_manifest
from .metrics import (
    DEFAULT_CONFIDENCE_WINDOW_MS,
    boundary_metrics,
    confidence_metrics,
    raw_boundary_rows,
    slice_metrics,
)
from .schema import assert_valid_manifest, assert_valid_result


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert_valid_manifest(payload)
    return payload


def _metrics(predictions: list[dict], line_predictions: list[dict], slice_keys: list[str], confidence_window_ms: float) -> dict:
    metrics = {
        "words": boundary_metrics(predictions, unit="word"),
        "raw_words": raw_boundary_rows(predictions),
        "confidence": confidence_metrics(predictions, window_ms=confidence_window_ms),
    }
    if line_predictions:
        metrics["lines"] = boundary_metrics(line_predictions, unit="line")
        metrics["raw_lines"] = raw_boundary_rows(line_predictions)
    if predictions and slice_keys:
        metrics["slices"] = slice_metrics(predictions, slice_keys, unit="word")
    if line_predictions and slice_keys:
        metrics["line_slices"] = slice_metrics(line_predictions, slice_keys, unit="line")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or package a versioned accuracy evaluation")
    parser.add_argument("--manifest", type=Path, required=False)
    parser.add_argument("--system", default="ttml-fixer")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--predictions", "--word-predictions", dest="predictions", type=Path, help="JSONL raw per-word predictions")
    parser.add_argument("--line-predictions", type=Path, help="JSONL raw per-line predictions")
    parser.add_argument("--slice", dest="slices", action="append", default=[], help="Prediction metadata key to slice by, repeatable")
    parser.add_argument(
        "--confidence-window-ms",
        type=float,
        default=DEFAULT_CONFIDENCE_WINDOW_MS,
        help="Named confidence event window in ms: confidence is the probability of |start error| <= window (default 200)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.confidence_window_ms) or args.confidence_window_ms < 0:
        parser.error("--confidence-window-ms must be a finite non-negative number")
    try:
        manifest = _load_manifest(args.manifest) if args.manifest else {"version": "inline", "tracks": []}
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    predictions = _load_jsonl(args.predictions) if args.predictions else []
    line_predictions = _load_jsonl(args.line_predictions) if args.line_predictions else []
    repo_root = Path(__file__).resolve().parents[2]
    environment = capture_environment(repo_root)
    dataset_lock = manifest_lock(manifest, [])
    row = {
        "schema_version": "eval-v2",
        "run_id": uuid.uuid4().hex,
        "tag": args.tag,
        "system": args.system,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": environment.get("git", {}),
        "environment": environment,
        "config": {"system": args.system, "slices": args.slices, "confidence_window_ms": args.confidence_window_ms},
        "dataset": {
            "manifest": str(args.manifest) if args.manifest else None,
            "manifest_hash": hash_manifest(manifest),
            "version": manifest.get("version"),
            "lock": dataset_lock,
        },
        "metrics": _metrics(predictions, line_predictions, args.slices or ["genre"], args.confidence_window_ms),
        "predictions": predictions,
        "line_predictions": line_predictions,
    }
    try:
        assert_valid_result(row)
    except ValueError as error:
        # Reject invalid prediction records explicitly (non-finite values,
        # invalid spans, duplicate record keys): never silently aggregate.
        print(error, file=sys.stderr)
        return 2
    destination = args.output or Path("eval_v2") / "runs" / f"{args.tag}-{row['run_id'][:8]}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(row, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(json.dumps(row["metrics"], indent=2, sort_keys=True, allow_nan=False))
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
