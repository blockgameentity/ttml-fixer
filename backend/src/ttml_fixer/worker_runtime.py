"""Spawn-safe inference-child runtime for :mod:`ttml_fixer.worker`.

This module is intentionally light at import time.  The supervisor imports it
without importing Torch, NumPy, the pipeline, or provider/model code.  A spawned
child calls :func:`inference_child_main`; only the real processor imports the
pipeline, and it does so after the child has applied CPU thread settings.

IPC is newline-free JSON over ``Connection.send_bytes``.  Commands contain
opaque artifact references and bounded normalized metadata; audio and result
payloads stay in the private artifact spool.  The child writes result JSON as
an artifact and returns only its reference to the supervisor, which owns all
SQLite registration and fenced publication.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

MAX_IPC_BYTES = 512 * 1024
MAX_RESULT_ARTIFACT_BYTES = 32 * 1024 * 1024
MAX_AUDIO_BYTES = 1024 * 1024 * 1024  # hard ceiling; the profile limit is lower by default
PROTOCOL_VERSION = 1
logger = logging.getLogger("ttml_fixer.worker_runtime")

_ALLOWED_INPUT_KEYS = {
    "upload": frozenset({
        "mode", "content_sha256", "lyrics", "sentences", "context",
    }),
    "search": frozenset({
        "mode", "query", "duration_ms", "lyrics", "sentences", "title",
        "artists", "album", "spotify_uri", "provider_recording_id",
        "version_tags", "isrc", "context",
    }),
}


class ChildProtocolError(RuntimeError):
    """Malformed or oversized supervisor/child IPC."""


class ChildExecutionError(RuntimeError):
    """Safe worker failure with a bounded machine-readable error code."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = str(code)[:64]
        self.message = (message or self.code.replace("_", " "))[:300]
        super().__init__(self.message)


def encode_message(message: dict[str, Any], *, limit: int = MAX_IPC_BYTES) -> bytes:
    """Encode one bounded JSON IPC message (never pickle arbitrary objects)."""
    try:
        payload = json.dumps(
            message, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ChildProtocolError("worker IPC message is not JSON serializable") from exc
    if len(payload) > limit:
        raise ChildProtocolError(f"worker IPC message exceeds {limit} bytes")
    return payload


def decode_message(payload: bytes) -> dict[str, Any]:
    """Decode a bounded JSON object from child IPC."""
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ChildProtocolError("worker IPC message is invalid JSON") from exc
    if not isinstance(value, dict):
        raise ChildProtocolError("worker IPC message must be a JSON object")
    return value


def _validate_command(command: dict[str, Any]) -> dict[str, Any]:
    if command.get("protocol") != PROTOCOL_VERSION or command.get("type") != "run":
        raise ChildProtocolError("unsupported worker IPC protocol")
    work_id = command.get("work_id")
    generation = command.get("fencing_generation")
    metadata = command.get("metadata")
    if not isinstance(work_id, str) or len(work_id) > 128:
        raise ChildProtocolError("invalid work reference")
    if not isinstance(generation, int) or generation < 1:
        raise ChildProtocolError("invalid fencing generation")
    if not isinstance(metadata, dict):
        raise ChildProtocolError("normalized metadata must be an object")
    mode = metadata.get("mode")
    if mode not in _ALLOWED_INPUT_KEYS:
        raise ChildProtocolError("unsupported work mode")
    if set(metadata) - _ALLOWED_INPUT_KEYS[mode]:
        raise ChildProtocolError("normalized metadata contains unknown fields")
    if len(encode_message(metadata)) > MAX_IPC_BYTES - 4096:
        raise ChildProtocolError("normalized metadata is too large")
    input_ref = command.get("input_artifact")
    if not isinstance(command.get("attempt"), int) or command["attempt"] < 1:
        raise ChildProtocolError("invalid execution attempt")
    if mode == "upload":
        if not isinstance(input_ref, dict):
            raise ChildProtocolError("upload has no artifact reference")
        for name in ("id", "path_token", "sha256", "size"):
            if name not in input_ref:
                raise ChildProtocolError("invalid input artifact reference")
        if not isinstance(input_ref["size"], int) or input_ref["size"] < 0:
            raise ChildProtocolError("invalid input artifact size")
        if input_ref["size"] > MAX_AUDIO_BYTES:
            raise ChildProtocolError("input artifact exceeds configured upload bound")
        if any(not isinstance(input_ref[name], str) or len(input_ref[name]) > 256
               for name in ("id", "path_token", "sha256")):
            raise ChildProtocolError("invalid input artifact identity")
    elif input_ref is not None:
        raise ChildProtocolError("search work must not carry an upload artifact")
    cache_request = command.get("cache_request")
    if cache_request is not None:
        if not isinstance(cache_request, dict):
            raise ChildProtocolError("cache request must be an object")
        if set(cache_request) - {"kind", "owner", "scope", "recording_identity"}:
            raise ChildProtocolError("cache request contains unknown fields")
        if cache_request.get("kind") != mode:
            raise ChildProtocolError("cache request mode does not match work mode")
        if not all(
            isinstance(cache_request.get(name), str)
            and 0 < len(cache_request[name]) <= 256
            for name in ("owner", "scope")
        ):
            raise ChildProtocolError("cache request scope is invalid")
        if not isinstance(cache_request.get("recording_identity"), dict):
            raise ChildProtocolError("cache recording identity must be an object")
        if len(encode_message(cache_request, limit=16 * 1024)) > 16 * 1024:
            raise ChildProtocolError("cache request exceeds metadata bound")
    return command


def _artifact_ref(module: Any, raw: dict[str, Any]):
    return module.ArtifactRef(
        str(raw["id"]),
        str(raw["path_token"]),
        str(raw["sha256"]),
        int(raw["size"]),
        str(raw.get("kind") or "input"),
    )


def _artifact_payload(ref: Any) -> dict[str, Any]:
    return {
        "id": str(ref.id),
        "path_token": str(ref.path_token),
        "sha256": str(ref.sha256),
        "size": int(ref.size),
        "kind": str(getattr(ref, "kind", "input")),
    }


def _safe_failure_code(exc: BaseException, phase: str) -> str:
    """Map exceptions to bounded error codes without returning raw exception text."""
    name = type(exc).__name__
    module = type(exc).__module__
    if isinstance(exc, FileNotFoundError) or name in {"ArtifactMissingError", "InputArtifactMissing"}:
        return "input_missing"
    if name == "ModelError" or module.endswith("model_registry"):
        return "models_unavailable"
    if isinstance(exc, ChildExecutionError):
        return exc.code
    if phase != "downloading" and isinstance(exc, ImportError):
        return "models_unavailable"
    if phase == "downloading":
        return "download_failed"
    if name in {"ArtifactTooLargeError", "SpoolCapacityError", "DiskReserveError"}:
        return "artifact_storage_limit"
    return "processing_failed"


def _load_processor(specification: str | None) -> Callable[..., Any]:
    if not specification:
        return _process_real
    if ":" not in specification:
        raise ChildProtocolError("processor must be specified as module:callable")
    module_name, name = specification.split(":", 1)
    if not module_name or not name:
        raise ChildProtocolError("processor must be specified as module:callable")
    function = getattr(importlib.import_module(module_name), name, None)
    if not callable(function):
        raise ChildProtocolError("configured child processor is not callable")
    return function


def _result_to_dict(result: Any) -> dict[str, Any]:
    dump = getattr(result, "model_dump", None)
    if callable(dump):
        value = dump(mode="json")
    elif isinstance(result, dict):
        value = result
    else:
        raise ChildExecutionError("invalid_result", "inference returned an invalid result")
    if not isinstance(value, dict):
        raise ChildExecutionError("invalid_result", "inference returned an invalid result")
    return value


def _source_identity_for_result(
    mode: str, metadata: Mapping[str, Any], file_bytes: bytes
) -> dict[str, Any]:
    """Describe bytes actually supplied to the pipeline, never a query guess."""
    source: dict[str, Any] = {
        "provider": "upload" if mode == "upload" else "youtube_music",
        "content_sha256": hashlib.sha256(file_bytes).hexdigest(),
    }
    if mode == "search":
        source.update(
            {
                "recording_id": metadata.get("provider_recording_id") or None,
                "spotify_uri": metadata.get("spotify_uri") or None,
                "isrc": metadata.get("isrc") or None,
                "version_tags": list(metadata.get("version_tags") or []),
            }
        )
    return source


async def _process_real(
    request: dict[str, Any],
    artifacts: Any,
    emit: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> dict[str, Any]:
    """Run the normal pipeline in the isolated inference child."""
    metadata = request["metadata"]
    mode = metadata["mode"]
    workdir: Any | None = None
    file_bytes: bytes
    if mode == "search":
        emit({"type": "phase", "phase": "downloading"})
        # Import provider/downloader code only in the isolated child.
        from ttml_fixer.services import downloader

        try:
            context_json = dict(metadata.get("context") or {})
            audio_path, _duration = await downloader.download_and_verify(
                str(metadata.get("query") or ""),
                int(metadata["duration_ms"]) if metadata.get("duration_ms") else None,
                expected_title=metadata.get("title"),
                expected_artists=list(metadata.get("artists") or []),
                expected_album=metadata.get("album"),
                expected_isrc=metadata.get("isrc") or context_json.get("isrc"),
                expected_version_tags=list(metadata.get("version_tags") or []),
                spotify_uri=metadata.get("spotify_uri"),
            )
            workdir = getattr(audio_path, "parent", None)
            audio_path = Path(audio_path)
            audio_limit = int(request.get("max_audio_bytes", MAX_AUDIO_BYTES))
            if audio_path.stat().st_size > audio_limit:
                raise ChildExecutionError("input_too_large", "download exceeds worker input bound")
            file_bytes = await asyncio.to_thread(audio_path.read_bytes)
        finally:
            if workdir is not None:
                with contextlib.suppress(Exception):
                    await downloader.cleanup_dir(workdir)
    elif mode == "upload":
        emit({"type": "phase", "phase": "transcribing"})
        from ttml_fixer.services import artifact_store

        ref = _artifact_ref(artifact_store, request["input_artifact"])
        if not artifacts.verify(ref):
            raise ChildExecutionError("input_missing", "input artifact is missing or corrupt")
        audio_limit = int(request.get("max_audio_bytes", MAX_AUDIO_BYTES))
        with artifacts.open_read(ref) as reader:
            file_bytes = reader.read(audio_limit + 1)
        if len(file_bytes) > audio_limit:
            raise ChildExecutionError("input_too_large", "input artifact exceeds upload limit")
    else:  # pragma: no cover - command validation guards this
        raise ChildProtocolError("unsupported work mode")

    source_identity = _source_identity_for_result(mode, metadata, file_bytes)
    cache_request = request.get("cache_request")
    output_identity = None
    if isinstance(cache_request, Mapping):
        try:
            from ttml_fixer.services import cache_identity

            output_identity = cache_identity.verified_output_identity(
                kind=str(cache_request.get("kind") or mode),
                owner=str(cache_request.get("owner") or ""),
                scope=str(cache_request.get("scope") or ""),
                source_identity=source_identity,
                recording_identity=cache_request.get("recording_identity") or {},
                lyrics=metadata.get("lyrics") or None,
                sentences=metadata.get("sentences") or None,
                source_lines=(metadata.get("context") or {}).get("sourceLines") or [],
                lyrics_level=(metadata.get("context") or {}).get("lyricsLevel"),
                locale=(metadata.get("context") or {}).get("locale"),
                pipeline=cache_identity.pipeline_identity(),
            )
        except Exception:  # noqa: BLE001 - identity resolution is optional
            logger.warning("worker cache identity probe failed; continuing uncached", exc_info=True)
    if isinstance(output_identity, Mapping) and output_identity.get("cacheable") is True:
        decision = emit({
            "type": "cache_probe",
            "work_id": request["work_id"],
            "fencing_generation": request["fencing_generation"],
            "scope": output_identity["scope"],
            "output_key": output_identity["key"],
            "schema_fingerprint": output_identity["schema_fingerprint"],
            "config_fingerprint": output_identity["config_fingerprint"],
            "model_fingerprint": output_identity["model_fingerprint"],
            "source_identity": output_identity["source_identity"],
        })
        if (
            isinstance(decision, Mapping)
            and decision.get("type") == "cache_decision"
            and decision.get("hit") is True
            and isinstance(decision.get("artifact"), dict)
        ):
            return {
                "id": request["work_id"],
                "status": "completed",
                "_cache_artifact": decision["artifact"],
            }

    emit({"type": "phase", "phase": "transcribing"})
    context = None
    if metadata.get("context"):
        try:
            from ttml_fixer.models import TrackContext

            context = TrackContext.model_validate(metadata["context"])
        except Exception:
            # Presentation context is optional; pipeline validation owns the
            # acoustic input.  A malformed optional context is not a crash.
            context = None
    from ttml_fixer.services.pipeline import process_audio

    result = await process_audio(
        file_bytes,
        metadata.get("lyrics") or None,
        metadata.get("sentences") or None,
        context=context,
    )
    result_dict = _result_to_dict(result)
    result_dict["id"] = request["work_id"]
    provenance = result_dict.get("provenance")
    provenance = dict(provenance) if isinstance(provenance, dict) else {}
    provenance["source_identity"] = source_identity
    result_dict["provenance"] = provenance
    status = result_dict.get("status")
    if status != "completed":
        raise ChildExecutionError("processing_failed", "pipeline did not complete successfully")
    return result_dict


def _process_mock(
    request: dict[str, Any],
    artifacts: Any,
    emit: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> dict[str, Any]:
    """Lightweight, explicit synthetic output used by mock worker mode.

    It shares the exact process, claim, lease, artifact, and fencing lifecycle
    with real execution, but never imports a model stack and is marked
    non-acoustic.  It is not suitable as a trusted cache result.
    """
    metadata = request["metadata"]
    if metadata.get("mode") == "upload":
        from ttml_fixer.services import artifact_store

        ref = _artifact_ref(artifact_store, request["input_artifact"])
        if not artifacts.verify(ref):
            raise ChildExecutionError("input_missing", "input artifact is missing or corrupt")
        audio_limit = int(request.get("max_audio_bytes", MAX_AUDIO_BYTES))
        with artifacts.open_read(ref) as reader:
            if len(reader.read(audio_limit + 1)) > audio_limit:
                raise ChildExecutionError("input_too_large", "input artifact exceeds upload limit")
    elif metadata.get("mode") == "search":
        emit({"type": "phase", "phase": "downloading"})
    emit({"type": "phase", "phase": "transcribing"})
    return {
        "id": request["work_id"],
        "status": "completed",
        "ttml_content": None,
        "words": [],
        "error": None,
        "degraded": ["mock_inference"],
        "notes": ["Synthetic mock worker result; no model inference was performed."],
        "timings_ms": {},
        "provenance": {"worker_mode": "mock", "synthetic": True},
        "confidence": {},
        "recording_identity": {},
        "verification": {"total": 0, "not_asserted": 0},
        "non_acoustic": True,
        "layer_rendering": "single",
        "schema_version": 2,
    }


def _write_result(
    artifacts: Any,
    result: dict[str, Any],
    *,
    mock: bool,
) -> dict[str, Any]:
    payload = json.dumps(
        result, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if len(payload) > MAX_RESULT_ARTIFACT_BYTES:
        raise ChildExecutionError("result_too_large", "result artifact exceeds worker bound")
    ref = artifacts.put_stream(payload, max_bytes=len(payload))
    ref = replace(ref, kind="mock-result" if mock else "result")
    return _artifact_payload(ref)


def inference_child_main(
    connection: Any,
    child_options: dict[str, Any],
    processor_spec: str | None = None,
) -> None:
    """Spawn target; one process handles multiple jobs and retains models.

    The worker thread environment is applied by the supervisor before spawn;
    the Torch thread limits are initialized here before the real processor can
    import the pipeline/model modules.  All failures sent back over IPC are
    bounded codes, never arbitrary exception text or credentials.
    """
    phase = "starting"
    event_loop: asyncio.AbstractEventLoop | None = None
    try:
        from ttml_fixer.config import worker_startup
        from ttml_fixer.services import artifact_store

        startup = worker_startup()
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
        settings = child_options
        artifacts = artifact_store.ArtifactStore(
            settings["spool_root"],
            spool_max_bytes=int(settings["spool_max_bytes"]),
            disk_reserve_bytes=int(settings["disk_reserve_bytes"]),
        )
        processor = _process_mock if bool(settings.get("mock_mode")) else _load_processor(processor_spec)
        connection.send_bytes(encode_message({
            "type": "ready",
            "protocol": PROTOCOL_VERSION,
            "mock_mode": bool(settings.get("mock_mode")),
            "worker_state": startup.get("worker_state", {}),
        }))
        while True:
            try:
                raw = connection.recv_bytes(MAX_IPC_BYTES)
            except EOFError:
                return
            command = decode_message(raw)
            if command.get("type") == "stop":
                connection.send_bytes(encode_message({"type": "stopped"}))
                return
            command = _validate_command(command)
            command["max_audio_bytes"] = min(
                MAX_AUDIO_BYTES,
                max(1, int(settings.get("max_audio_bytes", MAX_AUDIO_BYTES))),
            )
            phase = "pending"
            request = command

            def emit(message: dict[str, Any]) -> dict[str, Any] | None:
                if message.get("type") == "phase":
                    nonlocal phase
                    phase = str(message.get("phase") or "pending")
                connection.send_bytes(encode_message(message, limit=16 * 1024))
                if message.get("type") == "cache_probe":
                    try:
                        response = decode_message(connection.recv_bytes(16 * 1024))
                    except (EOFError, OSError) as exc:
                        raise ChildProtocolError("cache probe response was interrupted") from exc
                    if response.get("type") != "cache_decision":
                        raise ChildProtocolError("cache probe response has an invalid type")
                    return response
                return None

            try:
                if processor is _process_mock:
                    result = processor(request, artifacts, emit)
                else:
                    result = processor(request, artifacts, emit)
                if asyncio.iscoroutine(result):
                    if event_loop is None:
                        raise ChildProtocolError("child event loop is unavailable")
                    result = event_loop.run_until_complete(result)
                result_dict = _result_to_dict(result)
                cached_artifact = result_dict.pop("_cache_artifact", None)
                if result_dict.get("status") != "completed":
                    raise ChildExecutionError(
                        "processing_failed", "pipeline did not complete successfully"
                    )
                result_dict["id"] = request["work_id"]
                mock = bool(settings.get("mock_mode"))
                if cached_artifact is not None:
                    ref_obj = _artifact_ref(artifact_store, cached_artifact)
                    if (
                        mock
                        or ref_obj.kind.startswith("mock")
                        or not artifacts.verify(ref_obj)
                    ):
                        raise ChildExecutionError(
                            "invalid_result", "cached result artifact failed verification"
                        )
                    ref = _artifact_payload(ref_obj)
                else:
                    ref = _write_result(artifacts, result_dict, mock=mock)
                connection.send_bytes(encode_message({
                    "type": "result",
                    "work_id": request["work_id"],
                    "fencing_generation": request["fencing_generation"],
                    "artifact": ref,
                    "cache_hit": cached_artifact is not None,
                    "mock_mode": mock,
                }))
            except BaseException as exc:
                # SystemExit/KeyboardInterrupt are reported as child failures;
                # a hard process exit still exercises supervisor crash recovery.
                code = _safe_failure_code(exc, phase)
                retryable = code == "download_failed" and request["metadata"].get("mode") == "search"
                connection.send_bytes(encode_message({
                    "type": "error",
                    "work_id": request["work_id"],
                    "fencing_generation": request["fencing_generation"],
                    "error_code": code,
                    "retryable": retryable,
                    "phase": phase,
                }))
    except BaseException as exc:
        # Startup/protocol errors are intentionally summarized.  The child
        # never logs raw request metadata or exception strings.
        with contextlib.suppress(Exception):
            connection.send_bytes(encode_message({
                "type": "startup_error",
                "error_code": _safe_failure_code(exc, phase),
            }, limit=16 * 1024))
    finally:
        if event_loop is not None and not event_loop.is_closed():
            with contextlib.suppress(Exception):
                event_loop.run_until_complete(event_loop.shutdown_asyncgens())
            with contextlib.suppress(Exception):
                event_loop.run_until_complete(event_loop.shutdown_default_executor())
            event_loop.close()
        with contextlib.suppress(Exception):
            connection.close()


__all__ = [
    "ChildExecutionError",
    "ChildProtocolError",
    "MAX_AUDIO_BYTES",
    "MAX_IPC_BYTES",
    "MAX_RESULT_ARTIFACT_BYTES",
    "PROTOCOL_VERSION",
    "decode_message",
    "encode_message",
    "inference_child_main",
]
