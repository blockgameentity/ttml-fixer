"""Deterministic fake processor loaded only by worker-runtime subprocess tests."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

_loaded_pid: int | None = None
_model_load_count = 0
_call_count = 0


def fake_processor(request: dict[str, Any], artifacts: Any, emit: Any) -> dict[str, Any]:
    """Return synthetic completion, with opt-in crash/block fault injection."""
    global _loaded_pid, _model_load_count, _call_count
    pid = os.getpid()
    if _loaded_pid != pid:
        _loaded_pid = pid
        _model_load_count += 1
    _call_count += 1

    metadata = request["metadata"]
    if metadata.get("mode") == "upload":
        from ttml_fixer.services.artifact_store import ArtifactRef

        raw = request["input_artifact"]
        ref = ArtifactRef(
            raw["id"], raw["path_token"], raw["sha256"], raw["size"], raw.get("kind", "input")
        )
        if not artifacts.verify(ref):
            raise FileNotFoundError("fake input missing")
        with artifacts.open_read(ref) as reader:
            # Exercise reference-only IPC without sending media bytes through
            # the supervisor connection.
            observed = len(reader.read(1024 * 1024 + 1))
    else:
        observed = 0

    behavior = os.environ.get("TTML_TEST_WORKER_BEHAVIOR", "normal")
    ready_file = os.environ.get("TTML_TEST_WORKER_READY_FILE")
    if ready_file:
        Path(ready_file).write_text(str(pid), encoding="ascii")

    if behavior == "block":
        release_file = Path(os.environ["TTML_TEST_WORKER_RELEASE_FILE"])
        deadline = time.monotonic() + 20.0
        while not release_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
    if behavior == "crash-first" and int(request.get("attempt", 1)) == 1:
        os._exit(73)
    if behavior == "raise":
        raise RuntimeError("deliberate fake processing failure")

    emit({"type": "phase", "phase": "aligning"})
    return {
        "id": request["work_id"],
        "status": "completed",
        "ttml_content": "<tt><body><div /></body></tt>",
        "words": [],
        "error": None,
        "degraded": ["synthetic_fake_processor"],
        "notes": [],
        "timings_ms": {},
        "provenance": {
            "synthetic": True,
            "child_pid": pid,
            "model_load_count": _model_load_count,
            "call_count": _call_count,
            "attempt": int(request.get("attempt", 1)),
            "observed_input_bytes": observed,
        },
        "confidence": {},
        "recording_identity": {},
        "verification": {"total": 0, "not_asserted": 0},
        "non_acoustic": True,
        "layer_rendering": "single",
        "schema_version": 2,
    }


def cache_probe_processor(request: dict[str, Any], artifacts: Any, emit: Any) -> dict[str, Any]:
    """Exercise the real supervisor cache-probe request/response protocol."""
    from ttml_fixer.services import artifact_store, cache_identity
    from ttml_fixer.worker_runtime import _source_identity_for_result

    metadata = request["metadata"]
    raw_ref = request["input_artifact"]
    ref = artifact_store.ArtifactRef(
        raw_ref["id"], raw_ref["path_token"], raw_ref["sha256"],
        raw_ref["size"], raw_ref.get("kind", "input"),
    )
    if not artifacts.verify(ref):
        raise FileNotFoundError("fake cache probe input missing")
    with artifacts.open_read(ref) as reader:
        file_bytes = reader.read()
    source = _source_identity_for_result("upload", metadata, file_bytes)
    pipeline = {
        "schema": {"cache_identity": 1, "pipeline": 4, "result": 2},
        "configuration": {"device": "cpu", "dtype": "fp32"},
        "models": {"asr": {"revision": "a" * 40}},
        "models_resolved": True,
        "device_resolved": True,
        "cacheable": True,
    }
    cache_identity.pipeline_identity = lambda: pipeline
    cache_request = request["cache_request"]
    identity = cache_identity.verified_output_identity(
        kind=cache_request["kind"],
        owner=cache_request["owner"],
        scope=cache_request["scope"],
        source_identity=source,
        recording_identity=cache_request["recording_identity"],
        lyrics=metadata.get("lyrics") or None,
        sentences=metadata.get("sentences") or None,
        source_lines=(metadata.get("context") or {}).get("sourceLines") or [],
        lyrics_level=(metadata.get("context") or {}).get("lyricsLevel"),
        locale=(metadata.get("context") or {}).get("locale"),
        pipeline=pipeline,
    )
    decision = emit({
        "type": "cache_probe",
        "work_id": request["work_id"],
        "fencing_generation": request["fencing_generation"],
        "scope": identity["scope"],
        "output_key": identity["key"],
        "schema_fingerprint": identity["schema_fingerprint"],
        "config_fingerprint": identity["config_fingerprint"],
        "model_fingerprint": identity["model_fingerprint"],
        "source_identity": identity["source_identity"],
    })
    if not decision or decision.get("hit") is not True:
        raise RuntimeError("expected test cache hit")
    return {"status": "completed", "_cache_artifact": decision["artifact"]}
