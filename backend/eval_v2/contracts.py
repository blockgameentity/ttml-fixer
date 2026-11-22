"""Versioned contracts for local dataset ingestion and human annotations.

These contracts describe metadata and hashes.  They intentionally do not fetch
media, persist provider credentials, or require lyric/audio bytes in Git.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

ANNOTATION_SCHEMA_VERSION = "annotation-v1"
INGESTION_SCHEMA_VERSION = "ingestion-v1"
TOKEN_STATES = {"sung", "probably_sung", "uncertain", "unsung", "provider_only", "asr_only"}
VOCAL_LAYERS = {"lead", "backing", "vocalist_a", "vocalist_b", "ensemble", "unknown"}


def _number(value: Any, field: str, errors: list[str], *, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if value is None:
        errors.append(f"{field} must be numeric")
        return None
    if isinstance(value, bool):
        errors.append(f"{field} must be numeric")
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        errors.append(f"{field} must be numeric")
        return None
    if not math.isfinite(number):
        errors.append(f"{field} must be finite")
        return None
    if number < 0:
        errors.append(f"{field} must be non-negative")
        return None
    return number


def validate_annotation(annotation: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required = {"schema_version", "track_id", "recording", "tokens", "lines", "sections", "annotators"}
    errors.extend(f"missing annotation field: {key}" for key in sorted(required - annotation.keys()))
    if annotation.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        errors.append("annotation schema_version must be annotation-v1")
    if not isinstance(annotation.get("track_id"), str) or not annotation.get("track_id"):
        errors.append("annotation track_id must be a non-empty string")
    recording = annotation.get("recording")
    if not isinstance(recording, dict):
        errors.append("annotation recording must be an object")
    else:
        for key in ("source_item_id", "audio_sha256", "duration_ms"):
            if not recording.get(key):
                errors.append(f"recording missing {key}")
        _number(recording.get("duration_ms"), "recording.duration_ms", errors)
    tokens = annotation.get("tokens")
    if not isinstance(tokens, list):
        errors.append("annotation tokens must be a list")
        tokens = []
    previous_start = -1.0
    token_indexes: set[int] = set()
    for index, token in enumerate(tokens):
        prefix = f"tokens[{index}]"
        if not isinstance(token, dict):
            errors.append(f"{prefix} must be an object")
            continue
        for key in ("index", "display_text", "state", "layer"):
            if key not in token:
                errors.append(f"{prefix} missing {key}")
        token_index = token.get("index")
        if not isinstance(token_index, int) or isinstance(token_index, bool):
            errors.append(f"{prefix}.index must be an integer")
        elif token_index in token_indexes:
            errors.append(f"duplicate token index: {token_index}")
        else:
            token_indexes.add(token_index)
        if not isinstance(token.get("display_text"), str):
            errors.append(f"{prefix}.display_text must be a string")
        if token.get("state") not in TOKEN_STATES:
            errors.append(f"{prefix}.state is invalid")
        if token.get("layer") not in VOCAL_LAYERS:
            errors.append(f"{prefix}.layer is invalid")
        start = _number(token.get("start_ms"), f"{prefix}.start_ms", errors, allow_none=True)
        end = _number(token.get("end_ms"), f"{prefix}.end_ms", errors, allow_none=True)
        if token.get("state") in {"sung", "probably_sung"} and (start is None or end is None):
            errors.append(f"{prefix} sung token requires start_ms and end_ms")
        if start is not None and end is not None and end < start:
            errors.append(f"{prefix}.end_ms must be at least start_ms")
        if start is not None and start < previous_start:
            errors.append(f"{prefix}.start_ms is not monotonic")
        if start is not None:
            previous_start = start
    for collection_name in ("lines", "sections"):
        collection = annotation.get(collection_name)
        if not isinstance(collection, list):
            errors.append(f"annotation {collection_name} must be a list")
            continue
        for index, item in enumerate(collection):
            prefix = f"{collection_name}[{index}]"
            if not isinstance(item, dict):
                errors.append(f"{prefix} must be an object")
                continue
            for key in ("index", "token_indices", "start_ms", "end_ms"):
                if key not in item:
                    errors.append(f"{prefix} missing {key}")
            indices = item.get("token_indices")
            if not isinstance(indices, list) or not all(isinstance(value, int) for value in indices):
                errors.append(f"{prefix}.token_indices must be a list of integers")
            elif any(value not in token_indexes for value in indices):
                errors.append(f"{prefix}.token_indices references an unknown token")
            start = _number(item.get("start_ms"), f"{prefix}.start_ms", errors, allow_none=True)
            end = _number(item.get("end_ms"), f"{prefix}.end_ms", errors, allow_none=True)
            if start is not None and end is not None and end < start:
                errors.append(f"{prefix}.end_ms must be at least start_ms")
    annotators = annotation.get("annotators")
    if not isinstance(annotators, list) or not annotators:
        errors.append("annotation annotators must be a non-empty list of pseudonymous records")
    elif any(not isinstance(item, dict) or not item.get("id_hash") for item in annotators):
        errors.append("each annotator must have an id_hash and no raw identity")
    return errors


def validate_ingestion_record(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required = {"schema_version", "dataset_id", "dataset_version", "source_revision", "manifest_hash", "track_id", "split", "rights", "audio", "annotation"}
    errors.extend(f"missing ingestion field: {key}" for key in sorted(required - record.keys()))
    if record.get("schema_version") != INGESTION_SCHEMA_VERSION:
        errors.append("ingestion schema_version must be ingestion-v1")
    for key in ("dataset_id", "dataset_version", "source_revision", "manifest_hash", "track_id", "split"):
        if key in record and (not isinstance(record[key], str) or not record[key]):
            errors.append(f"ingestion {key} must be a non-empty string")
    rights = record.get("rights")
    if not isinstance(rights, dict):
        errors.append("ingestion rights must be an object")
    else:
        for key in ("license_id", "review_status", "use"):
            if not rights.get(key):
                errors.append(f"ingestion rights missing {key}")
        if rights.get("review_status") not in {"approved", "pending", "blocked", "not_applicable"}:
            errors.append("ingestion rights.review_status is invalid")
        if rights.get("review_status") != "approved" and rights.get("use") in {"gold_evaluation", "training"}:
            errors.append("unapproved rights cannot be used for gold evaluation or training")
    audio = record.get("audio")
    if not isinstance(audio, dict):
        errors.append("ingestion audio must be an object")
    else:
        for key in ("sha256", "duration_ms"):
            if not audio.get(key):
                errors.append(f"ingestion audio missing {key}")
        _number(audio.get("duration_ms"), "audio.duration_ms", errors)
        if "local_uri" in audio and not isinstance(audio["local_uri"], str):
            errors.append("audio.local_uri must be a string when present")
    annotation = record.get("annotation")
    if not isinstance(annotation, dict):
        errors.append("ingestion annotation must be an object")
    else:
        if not annotation.get("sha256"):
            errors.append("ingestion annotation missing sha256")
        if annotation.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
            errors.append("ingestion annotation schema_version must be annotation-v1")
    return errors


def validate_ingestion_manifest(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if payload.get("schema_version") != INGESTION_SCHEMA_VERSION:
        errors.append("ingestion manifest schema_version must be ingestion-v1")
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        return errors + ["ingestion manifest records must be a non-empty list"]
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append(f"records[{index}] must be an object")
            continue
        errors.extend(f"records[{index}] {error}" for error in validate_ingestion_record(record))
        track_id = record.get("track_id")
        if track_id in seen:
            errors.append(f"duplicate ingestion track_id: {track_id}")
        seen.add(str(track_id))
    return errors


def manifest_lock(dataset_manifest: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Create a deterministic metadata lock without copying local media."""
    canonical = json.dumps(dataset_manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    manifest_hash = hashlib.sha256(canonical).hexdigest()
    return {
        "schema_version": INGESTION_SCHEMA_VERSION,
        "dataset_id": dataset_manifest.get("id"),
        "dataset_version": dataset_manifest.get("version"),
        "manifest_hash": f"sha256:{manifest_hash}",
        "records": records,
    }


def assert_valid_annotation(annotation: dict[str, Any]) -> None:
    errors = validate_annotation(annotation)
    if errors:
        raise ValueError("invalid annotation: " + "; ".join(errors))


def assert_valid_ingestion_manifest(payload: dict[str, Any]) -> None:
    errors = validate_ingestion_manifest(payload)
    if errors:
        raise ValueError("invalid ingestion manifest: " + "; ".join(errors))
