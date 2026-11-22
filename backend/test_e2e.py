#!/usr/bin/env python3
"""Full end-to-end integration test for TTML Fixer.
Starts backend, simulates frontend workflow: upload -> poll -> download -> verify."""

import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave

if "pytest" in sys.modules:
    import pytest

    pytest.skip("script-style integration test; run directly", allow_module_level=True)

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["TTML_FIXER_MOCK_MODELS"] = "true"

# Start backend
print("1. Starting backend server...")
proc = subprocess.Popen(
    ["uv", "run", "uvicorn", "ttml_fixer.main:app", "--host", "0.0.0.0", "--port", "8000"],
    cwd=BACKEND_DIR,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
time.sleep(3)
print("   Backend running on :8000", flush=True)

BASE = "http://localhost:8000"


def get(path):
    return json.loads(urllib.request.urlopen(f"{BASE}{path}").read().decode())


# Health check
print("\n2. Health check...")
h = get("/health")
assert h["status"] == "ok", f"Health failed: {h}"
print("   OK", flush=True)

# Create test audio (5s silence)
print("\n3. Creating test audio...")
buf = io.BytesIO()
with wave.open(buf, "w") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(b"\x00\x00" * 16000 * 5)
wav_bytes = buf.getvalue()
print(f"   {len(wav_bytes)} bytes, 5s silence", flush=True)

# Upload (simulating frontend form submit)
print("\n4. Uploading audio + lyrics (simulating frontend)...")
boundary = "----FrontendBoundary"
body = b""
for name, filename, content in [("file", "test_song.mp3", wav_bytes)]:
    body += f"--{boundary}\r\n".encode()
    body += f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode()
    body += b"Content-Type: audio/mpeg\r\n\r\n"
    body += content + b"\r\n"
body += f"--{boundary}\r\n".encode()
body += b'Content-Disposition: form-data; name="lyrics"\r\n\r\n'
body += b"never gonna give you up never gonna let you down"
body += f"\r\n--{boundary}--\r\n".encode()

req = urllib.request.Request(
    f"{BASE}/api/upload",
    data=body,
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
)
resp = json.loads(urllib.request.urlopen(req).read().decode())
job_id = resp["id"]
print(f"   Job created: {job_id}", flush=True)

# Poll for completion (simulating frontend polling loop)
print("\n5. Polling job status (simulating frontend)...")
status = None
for attempt in range(10):
    time.sleep(0.5)
    status = get(f"/api/status/{job_id}")
    print(f"   [{attempt + 1}] {status['status']}", flush=True)
    if status["status"] == "completed":
        break
    elif status["status"] == "failed":
        print(f"   FAILED: {status.get('error')}")
        sys.exit(1)

assert status and status["status"] == "completed", f"Job did not complete: {status}"
print("   Done!", flush=True)

# Verify words
print("\n6. Verifying word timings...")
words = status.get("words", [])
assert len(words) > 0, "No words in result"
print(f"   {len(words)} words aligned:", flush=True)
for w in words:
    print(f"     {w['word']}: {w['start_ms']}-{w['end_ms']}ms", flush=True)

# Download TTML (simulating frontend download click)
print("\n7. Downloading TTML...")
req = urllib.request.Request(f"{BASE}/api/download/{job_id}")
ttml = urllib.request.urlopen(req).read().decode()
print(f"   {len(ttml)} chars", flush=True)

# Verify TTML structure
assert '<?xml version="1.0"' in ttml, "Missing XML declaration"
assert '<tt xmlns="http://www.w3.org/ns/ttml"' in ttml, "Missing TTML namespace"
assert "<body>" in ttml, "Missing body tag"
for w in words:
    assert w["word"] in ttml, f"Word '{w['word']}' missing from TTML"
print("   TTML validates!", flush=True)

# Print final TTML
print("\n8. Final TTML output:")
print("=" * 60)
print(ttml)
print("=" * 60)

proc.terminate()
proc.wait()
print("\n✅ ALL INTEGRATION TESTS PASSED")
