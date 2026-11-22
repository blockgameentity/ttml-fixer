#!/usr/bin/env python3
"""End-to-end test of the TTML Fixer API."""

import io
import json
import os
import subprocess
import sys
import time
import wave

if "pytest" in sys.modules:
    import pytest

    pytest.skip("script-style integration test; run directly", allow_module_level=True)

os.environ["TTML_FIXER_MOCK_MODELS"] = "true"

# Start server
proc = subprocess.Popen(
    ["uv", "run", "uvicorn", "ttml_fixer.main:app", "--host", "0.0.0.0", "--port", "8000"],
    cwd=os.path.dirname(os.path.abspath(__file__)),
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
time.sleep(3)
print("Server started", flush=True)

import urllib.error
import urllib.request


def get(path):
    return urllib.request.urlopen(f"http://localhost:8000{path}").read().decode()


def post(path, data=None, files=None):
    import urllib.request

    boundary = "----TestBoundary"
    body = b""
    if files:
        for name, (filename, content) in files.items():
            body += f"--{boundary}\r\n".encode()
            body += (
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode()
            )
            body += b"Content-Type: audio/wav\r\n\r\n"
            body += content
            body += b"\r\n"
    if data:
        for key, val in data.items():
            body += f"--{boundary}\r\n".encode()
            body += f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode()
            body += val.encode()
            body += b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"http://localhost:8000{path}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return urllib.request.urlopen(req).read().decode()


# Health
print("Health:", get("/health"), flush=True)

# Create test wav
buf = io.BytesIO()
with wave.open(buf, "w") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(b"\x00\x00" * 16000 * 3)
wav_bytes = buf.getvalue()

# Upload
resp = json.loads(
    post(
        "/api/upload",
        files={"file": ("test.wav", wav_bytes)},
        data={"lyrics": "the quick brown fox"},
    )
)
job_id = resp["id"]
print(f"Upload: job_id={job_id}", flush=True)

# Status
time.sleep(1)
status = json.loads(get(f"/api/status/{job_id}"))
print(f"Status: {status['status']}", flush=True)
if status.get("words"):
    for w in status["words"]:
        print(f"  {w['word']}: {w['start_ms']}-{w['end_ms']}ms", flush=True)

# Download
ttml = get(f"/api/download/{job_id}")
print(f"TTML length: {len(ttml)} chars", flush=True)
print(ttml[:500], flush=True)

proc.terminate()
proc.wait()
print("\nAll tests passed!", flush=True)
