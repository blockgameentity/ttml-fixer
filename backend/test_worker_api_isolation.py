"""R4 API-side worker-mode isolation tests (fresh-process, offline).

The subprocess arms the project's import guard before loading the API, enters
its real lifespan, and submits a generated WAV. This proves the worker-mode API
can start/read health/enqueue work without importing the Torch/model/pipeline
stack or depending on a running worker.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent


def test_worker_mode_api_startup_health_and_enqueue_are_model_stack_free(tmp_path):
    state_dir = tmp_path / "state"
    code = f"""\
import asyncio, io, json, os, sys, time, wave
sys.path.insert(0, {str(BACKEND)!r})
sys.path.insert(0, {str(BACKEND / "src")!r})
from test_support.guard import guard_offline

started = time.monotonic()
with guard_offline(block_network=False):
    from fastapi.testclient import TestClient
    from ttml_fixer import config
    from ttml_fixer.main import app

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\\x00\\x00" * 800)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200, health.text
        assert health.json()["worker"]["state"] == "offline"
        models = client.get("/api/models/status")
        assert models.status_code == 200, models.text
        assert models.json()["models"] == []
        assert models.json()["worker"]["state"] == "offline"
        missing_recording = client.get("/api/result-by-recording/no-such-recording")
        assert missing_recording.status_code == 404

        state_path = config.worker_state_path()
        state_path.parent.mkdir(parents=True, exist_ok=True)
        unsafe_state = {{
            "schema_version": 1, "state": "unsafe", "heartbeat_at": time.time(),
            "worker_id": "test-worker", "active_work_id": None,
            "memory_rss_bytes": 100, "memory_safe": False,
            "disk_free_bytes": 1000, "disk_safe": True,
            "last_error_code": "memory_limit_exceeded",
        }}
        state_path.write_text(json.dumps(unsafe_state), encoding="utf-8")
        blocked = client.post(
            "/api/upload",
            files={{"file": ("blocked.wav", buffer.getvalue(), "audio/wav")}},
            headers={{"x-ttml-fixer-principal": "subprocess-test"}},
        )
        assert blocked.status_code == 503
        blocked_body = blocked.json()
        assert blocked_body.get("code") == "insufficient_capacity"
        assert "retry_after_s" in blocked_body
        assert blocked.headers.get("Retry-After") is not None
        state_path.unlink()

        ack_response = client.post(
            "/api/upload",
            files={{"file": ("generated.wav", buffer.getvalue(), "audio/wav")}},
            headers={{"x-ttml-fixer-principal": "subprocess-test"}},
        )
        assert ack_response.status_code == 200, ack_response.text
        ack = ack_response.json()
        status = client.get(
            "/api/status/" + ack["id"],
            headers={{"x-ttml-fixer-principal": "subprocess-test"}},
        )
        assert status.status_code == 200, status.text
        body = status.json()
        assert body["status"] == "pending"
        assert body["queue"]["worker_state"] == "unknown"
        assert body["queue"]["eta_s"] is None

        ready_state = {{**unsafe_state, "state": "ready", "memory_safe": True}}
        state_path.write_text(json.dumps(ready_state), encoding="utf-8")
        persisted_health = client.get("/health").json()
        assert persisted_health["worker"]["state"] == "ready"
        assert client.get("/api/models/status").json()["worker"]["state"] == "ready"

for module_name in (
    "torch", "torchaudio", "transformers", "huggingface_hub", "numpy",
    "ttml_fixer.services.pipeline", "ttml_fixer.services.model_registry",
    "ttml_fixer.services.aligner", "ttml_fixer.services.transcriber",
    "ttml_fixer.services.separator", "ttml_fixer.services.ctc_aligner",
    "ttml_fixer.services.model_runtime", "ttml_fixer.services.kernels",
):
    assert module_name not in sys.modules, "worker-mode API imported " + module_name
assert time.monotonic() - started < 10, "API startup waited for worker/model readiness"
print("WORKER-API-ISOLATION-OK")
"""
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(
                [str(BACKEND / "src"), str(BACKEND), env.get("PYTHONPATH", "")]
            ),
            "TTML_FIXER_EXECUTION_MODE": "worker",
            "TTML_FIXER_STATE_DIR": str(state_dir),
            "TTML_FIXER_PROFILE": "homelab-cpu",
            "TTML_FIXER_AUTO_DOWNLOAD": "false",
            "TTML_FIXER_PRELOAD_MODELS": "false",
            # The assertions below are about worker-mode isolation, not about
            # this machine's free space: the default 5 GiB reserve made the
            # upload ack fail on a nearly full host.
            "TTML_FIXER_DISK_RESERVE_BYTES": "0",
        }
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-4000:] + result.stdout[-2000:]
    assert "WORKER-API-ISOLATION-OK" in result.stdout
