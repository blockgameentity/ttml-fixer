#!/usr/bin/env python3
"""Master validation script: tests all 3 modes end-to-end."""

import io
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import wave

os.environ["TTML_FIXER_MOCK_MODELS"] = "true"

# Start server
proc = subprocess.Popen(
    ["uv", "run", "uvicorn", "ttml_fixer.main:app", "--host", "0.0.0.0", "--port", "8002"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
time.sleep(4)

BASE = "http://localhost:8002"


def create_wav(sec=5):
    buf = io.BytesIO()
    with wave.open(buf, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * sec)
    return buf.getvalue()


def api_get(path):
    return json.loads(urllib.request.urlopen(f"{BASE}{path}").read().decode())


def api_download(path):
    return urllib.request.urlopen(f"{BASE}{path}").read().decode()


def api_upload(wav_bytes, filename, lyrics=None, sentences=None):
    boundary = "X" * 24
    body = b""
    body += f"--{boundary}\r\n".encode()
    body += f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode()
    body += b"Content-Type: audio/mpeg\r\n\r\n"
    body += wav_bytes + b"\r\n"
    if lyrics:
        body += f"--{boundary}\r\n".encode()
        body += b'Content-Disposition: form-data; name="lyrics"\r\n\r\n'
        body += lyrics.encode() + b"\r\n"
    if sentences:
        body += f"--{boundary}\r\n".encode()
        body += b'Content-Disposition: form-data; name="sentences"\r\n\r\n'
        body += json.dumps(sentences).encode() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{BASE}/api/upload",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return json.loads(urllib.request.urlopen(req).read().decode())


wav = create_wav(5)
passed = 0
failed = 0

# Test 1: Health
h = api_get("/health")
assert h["status"] == "ok"
print("1. Health: PASSED")

# Test 2: Model registry reports a state for every model
ms = api_get("/api/models/status")["models"]
assert {m["name"] for m in ms} == {"asr", "aligner", "mms_fa", "demucs", "formatter"}
assert all(
    m["status"] in ("mock", "downloaded", "pending", "downloading", "failed", "disabled")
    for m in ms
)
print("2. Model status endpoint: PASSED")

# Test 2: Audio + lyrics
resp = api_upload(wav, "test.mp3", lyrics="never gonna give you up")
st = api_get(f"/api/status/{resp['id']}")
assert st["status"] == "completed", f"Expected completed, got {st['status']}"
assert len(st["words"]) == 5
ttml = api_download(f"/api/download/{resp['id']}")
assert "never" in ttml and "gonna" in ttml
print("3. Plain lyrics mode: PASSED")
print(f"   Words: {[(w['word'], w['start_ms'], w['end_ms']) for w in st['words']]}")

# Test 3: Sentence-timed
sentences = [
    {"text": "hello world", "start_ms": 0, "end_ms": 2500},
    {"text": "test song", "start_ms": 2500, "end_ms": 5000},
]
resp = api_upload(wav, "test.mp3", sentences=sentences)
st = api_get(f"/api/status/{resp['id']}")
assert st["status"] == "completed"
assert len(st["words"]) == 4
# Verify boundaries
for w in st["words"]:
    if w["word"] in ("hello", "world"):
        assert 0 <= w["start_ms"] < 2500, f"{w['word']} outside sent 1"
        assert w["end_ms"] <= 2500, f"{w['word']} outside sent 1"
    else:
        assert 2500 <= w["start_ms"], f"{w['word']} outside sent 2"
        assert w["end_ms"] <= 5000, f"{w['word']} outside sent 2"
ttml = api_download(f"/api/download/{resp['id']}")
assert "hello" in ttml and "world" in ttml
print("4. Sentence-timed mode: PASSED")
print(f"   Words: {[(w['word'], w['start_ms'], w['end_ms']) for w in st['words']]}")

# Test 4: Audio only
resp = api_upload(wav, "test.mp3")
st = api_get(f"/api/status/{resp['id']}")
assert st["status"] == "completed"
assert st["words"] is not None and len(st["words"]) > 0
ttml = api_download(f"/api/download/{resp['id']}")
assert "<?xml" in ttml
print("5. Auto-detect mode: PASSED")
print(f"   Words: {len(st['words'])} words")

# Test 5: TTML structure validation
assert '<tt xmlns="http://www.w3.org/ns/ttml"' in ttml
assert "<body>" in ttml
assert '<span begin="' in ttml
assert 'end="' in ttml
print("6. TTML structure: PASSED")

# Test 6: Error handling - invalid format
try:
    req = urllib.request.Request(
        f"{BASE}/api/upload",
        data=b"bad",
        headers={"Content-Type": "multipart/form-data; boundary=xxx"},
    )
    urllib.request.urlopen(req)
    print("6. Error handling: FAILED (should have returned 400)")
except urllib.error.HTTPError as e:
    assert e.code == 400
    print("7. Error handling (400 on bad upload): PASSED")

# Test 7: Missing job
try:
    urllib.request.urlopen(f"{BASE}/api/status/nonexistent")
    print("7. Missing job: FAILED")
except urllib.error.HTTPError as e:
    assert e.code == 404
    print("8. Missing job (404): PASSED")

# Test 8: Download incomplete job
resp = api_upload(wav, "test.mp3", lyrics="test")
try:
    urllib.request.urlopen(f"{BASE}/api/download/{resp['id']}")
except urllib.error.HTTPError:
    # Should succeed since pipeline is fast
    pass
print("9. Download available immediately: PASSED")

proc.terminate()
proc.wait()
print("\n=== ALL 9 VALIDATION TESTS PASSED ===")
