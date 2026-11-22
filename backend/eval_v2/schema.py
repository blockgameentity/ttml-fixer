from __future__ import annotations

import math
from typing import Any

REQUIRED_RESULT_KEYS = {
    "schema_version", "run_id", "tag", "created_at", "git", "environment",
    "config", "dataset", "metrics", "predictions",
}
REQUIRED_TRACK_KEYS = {"id", "split"}
RECOMMENDED_TRACK_KEYS = {"audio_hash", "license"}
REQUIRED_WORD_KEYS = {"track_id", "word_index", "truth_start_ms", "truth_end_ms", "pred_start_ms", "pred_end_ms"}
REQUIRED_LINE_KEYS = {"track_id", "line_index", "truth_start_ms", "truth_end_ms", "pred_start_ms", "pred_end_ms"}


def _is_duplicate_key(seen: set[tuple[Any, Any]], key: tuple[Any, Any]) -> bool:
    try:
        if key in seen:
            return True
        seen.add(key)
    except TypeError:
        pass
    return False


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be an object"]
    if not manifest.get("version"):
        errors.append("manifest missing version")
    tracks = manifest.get("tracks")
    if not isinstance(tracks, list):
        errors.append("manifest tracks must be a list")
        return errors
    seen: set[str] = set()
    for i, track in enumerate(tracks):
        if not isinstance(track, dict):
            errors.append(f"tracks[{i}] must be an object")
            continue
        missing = REQUIRED_TRACK_KEYS - track.keys()
        for key in sorted(missing):
            errors.append(f"tracks[{i}] missing required field: {key}")
        track_id = track.get("id")
        if track_id in seen:
            errors.append(f"duplicate track id: {track_id}")
        if isinstance(track_id, str):
            seen.add(track_id)
        for key in sorted(RECOMMENDED_TRACK_KEYS - track.keys()):
            errors.append(f"tracks[{i}] missing reproducibility field: {key}")
    return errors


def validate_prediction(row: dict[str, Any], *, kind: str = "word") -> list[str]:
    required = REQUIRED_LINE_KEYS if kind == "line" else REQUIRED_WORD_KEYS
    errors = [f"missing {kind} prediction field: {key}" for key in sorted(required - row.keys())]
    index_key = "line_index" if kind == "line" else "word_index"
    if index_key in row and (isinstance(row[index_key], bool) or not isinstance(row[index_key], int)):
        errors.append(f"{kind} prediction field must be an integer: {index_key}")
    numbers: dict[str, float] = {}
    numeric_keys = sorted((required & row.keys()) - {index_key})
    if "duration_ms" in row:
        numeric_keys.append("duration_ms")
    for key in numeric_keys:
        if not key.endswith("_ms"):
            continue
        value = row[key]
        if isinstance(value, bool):
            errors.append(f"{kind} prediction field must be numeric: {key}")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{kind} prediction field must be numeric: {key}")
            continue
        if not math.isfinite(number):
            errors.append(f"{kind} prediction field must be finite: {key}")
            continue
        if number < 0:
            errors.append(f"{kind} prediction field must be non-negative: {key}")
            continue
        numbers[key] = number
    for prefix in ("truth", "pred"):
        start = numbers.get(f"{prefix}_start_ms")
        end = numbers.get(f"{prefix}_end_ms")
        if start is not None and end is not None and end < start:
            errors.append(f"{kind} prediction {prefix}_end_ms must be at least {prefix}_start_ms")
    duration = numbers.get("duration_ms")
    if duration is not None:
        for key, number in numbers.items():
            if key != "duration_ms" and number > duration:
                errors.append(f"{kind} prediction field out of range: {key} exceeds duration_ms")
    return errors


def validate_result(row: dict[str, Any]) -> list[str]:
    errors = [f"missing required field: {key}" for key in sorted(REQUIRED_RESULT_KEYS - row.keys())]
    if row.get("schema_version") != "eval-v2":
        errors.append("schema_version must be eval-v2")
    if not isinstance(row.get("predictions"), list):
        errors.append("predictions must be a list")
    else:
        seen_keys: set[tuple[Any, Any]] = set()
        for i, prediction in enumerate(row["predictions"]):
            if not isinstance(prediction, dict):
                errors.append(f"predictions[{i}] must be an object")
            else:
                errors.extend(f"predictions[{i}] {e}" for e in validate_prediction(prediction, kind="word"))
                key = (prediction.get("track_id"), prediction.get("word_index"))
                if key[0] is not None and key[1] is not None and _is_duplicate_key(seen_keys, key):
                    errors.append(f"predictions[{i}] duplicate record key: {key[0]}/{key[1]}")
    if "line_predictions" in row and not isinstance(row.get("line_predictions"), list):
        errors.append("line_predictions must be a list")
    elif isinstance(row.get("line_predictions"), list):
        seen_line_keys: set[tuple[Any, Any]] = set()
        for i, prediction in enumerate(row["line_predictions"]):
            if not isinstance(prediction, dict):
                errors.append(f"line_predictions[{i}] must be an object")
            else:
                errors.extend(f"line_predictions[{i}] {e}" for e in validate_prediction(prediction, kind="line"))
                key = (prediction.get("track_id"), prediction.get("line_index"))
                if key[0] is not None and key[1] is not None and _is_duplicate_key(seen_line_keys, key):
                    errors.append(f"line_predictions[{i}] duplicate record key: {key[0]}/{key[1]}")
    if not isinstance(row.get("metrics"), dict):
        errors.append("metrics must be an object")
    environment = row.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment must be an object")
    else:
        for key in ("git", "packages", "deterministic", "runtime", "models"):
            if key not in environment:
                errors.append(f"environment missing reproducibility field: {key}")
        if not isinstance(environment.get("git"), dict):
            errors.append("environment.git must be an object")
        elif not environment["git"].get("dirty_diff_hash"):
            errors.append("environment.git missing dirty_diff_hash")
    dataset = row.get("dataset")
    if not isinstance(dataset, dict):
        errors.append("dataset must be an object")
    else:
        if not dataset.get("manifest_hash"):
            errors.append("dataset missing manifest_hash")
        if not isinstance(dataset.get("lock"), dict):
            errors.append("dataset missing manifest lock")
    return errors


def assert_valid_manifest(manifest: dict[str, Any]) -> None:
    errors = validate_manifest(manifest)
    if errors:
        raise ValueError("invalid eval-v2 manifest: " + "; ".join(errors))


def assert_valid_result(row: dict[str, Any]) -> None:
    errors = validate_result(row)
    if errors:
        raise ValueError("invalid eval-v2 result: " + "; ".join(errors))
