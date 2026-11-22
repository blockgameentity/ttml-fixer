"""Explicit, privacy-preserving, bounded presentation feedback capture."""

from __future__ import annotations

import json
import math
import os
import stat
import threading
from collections import deque
from pathlib import Path
from typing import Any

MAX_FEEDBACK_RECORD_BYTES = 16 * 1024
MAX_FEEDBACK_FILE_BYTES = 16 * 1024 * 1024
MAX_MEMORY_FEEDBACK_RECORDS = 1000
MAX_FEEDBACK_DEPTH = 5
MAX_FEEDBACK_ITEMS = 128
MAX_FEEDBACK_NODES = 4096

_lock = threading.Lock()
_memory_feedback: deque[dict[str, Any]] = deque(maxlen=MAX_MEMORY_FEEDBACK_RECORDS)


class FeedbackPayloadError(ValueError):
    """Feedback contains unsupported or oversized presentation data."""


class FeedbackCapacityError(RuntimeError):
    """The configured feedback store has reached its retention limit."""


def _bounded_json_value(
    value: Any, *, depth: int = 0, budget: list[int] | None = None
) -> Any:
    if budget is None:
        budget = [MAX_FEEDBACK_NODES]
    budget[0] -= 1
    if budget[0] < 0:
        raise FeedbackPayloadError("Feedback contains too many values.")
    if depth > MAX_FEEDBACK_DEPTH:
        raise FeedbackPayloadError("Feedback nesting exceeds the supported limit.")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value.bit_length() > 1024:
            raise FeedbackPayloadError("Feedback contains an oversized number.")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FeedbackPayloadError("Feedback contains a non-finite number.")
        return value
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_FEEDBACK_RECORD_BYTES:
            raise FeedbackPayloadError("A feedback field exceeds the size limit.")
        return value
    if isinstance(value, dict):
        if len(value) > MAX_FEEDBACK_ITEMS:
            raise FeedbackPayloadError("Feedback contains too many fields.")
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 128:
                raise FeedbackPayloadError("Feedback field names are invalid.")
            result[key] = _bounded_json_value(
                item, depth=depth + 1, budget=budget
            )
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_FEEDBACK_ITEMS:
            raise FeedbackPayloadError("Feedback contains too many items.")
        return [
            _bounded_json_value(item, depth=depth + 1, budget=budget) for item in value
        ]
    raise FeedbackPayloadError("Feedback must contain JSON-compatible values.")


def record_feedback(payload: dict[str, Any]) -> dict[str, Any]:
    """Store one explicitly opted-in, size-bounded feedback event."""
    if not isinstance(payload, dict):
        raise FeedbackPayloadError("Feedback must be a JSON object.")
    record = _bounded_json_value(payload)
    if record.get("opted_in") is not True:
        raise FeedbackPayloadError("Feedback requires explicit opt-in.")
    record.setdefault("schema_version", 1)
    encoded = json.dumps(
        record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    encoded_bytes = encoded.encode("utf-8")
    if len(encoded_bytes) > MAX_FEEDBACK_RECORD_BYTES:
        raise FeedbackPayloadError("Feedback exceeds the 16 KiB size limit.")
    with _lock:
        path_value = os.environ.get("TTML_FIXER_FEEDBACK_PATH", "").strip()
        if path_value:
            path = Path(path_value).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(path, flags, 0o600)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise FeedbackPayloadError("Feedback storage must be a regular file.")
                fchmod = getattr(os, "fchmod", None)
                if fchmod is not None:
                    fchmod(fd, 0o600)
                if os.fstat(fd).st_size + len(encoded_bytes) + 1 > MAX_FEEDBACK_FILE_BYTES:
                    raise FeedbackCapacityError("Feedback retention capacity is full.")
                with os.fdopen(fd, "a", encoding="utf-8") as handle:
                    fd = -1
                    handle.write(encoded + "\n")
            finally:
                if fd >= 0:
                    os.close(fd)
        else:
            _memory_feedback.append(record)
    return {"accepted": True, "schema_version": record["schema_version"]}


def feedback_count() -> int:
    """Return the in-memory count, useful for diagnostics and tests."""
    with _lock:
        return len(_memory_feedback)


def clear_memory_feedback() -> None:
    """Clear development-only in-memory records."""
    with _lock:
        _memory_feedback.clear()
