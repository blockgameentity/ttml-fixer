#!/usr/bin/env python3
"""End-to-end test for all three input modes: auto, lyrics, sentences."""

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
proc = subprocess.Popen(
    ["uv", "run", "uvicorn", "ttml_fixer.main:app", "--host", "0.0.0.0", "--port", "8001"],
    cwd=BACKEND_DIR,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
time.sleep(3)

BASE = "http://localhost:8001"


def create_test_wav(seconds=3):
    buf = io.BytesIO()
    with wave.open(buf, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * seconds)
    return buf.getvalue()


def upload(file_bytes, filename, lyrics=None, sentences=None):
    boundary = "----Boundary"
    body = b""
    body += f"--{boundary}\r\n".encode()
    body += f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode()
    body += b"Content-Type: audio/mpeg\r\n\r\n"
    body += file_bytes + b"\r\n"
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


def get_status(job_id):
    return json.loads(urllib.request.urlopen(f"{BASE}/api/status/{job_id}").read().decode())


def get_ttml(job_id):
    return urllib.request.urlopen(f"{BASE}/api/download/{job_id}").read().decode()


errors = []

# Test 1: Plain lyrics mode
print("=== TEST 1: Plain lyrics ===")
wav = create_test_wav(3)
resp = upload(wav, "test.mp3", lyrics="hello world test")
st = get_status(resp["id"])
assert st["status"] == "completed", f"Failed: {st}"
assert len(st["words"]) == 3, f"Expected 3 words: {st['words']}"
print(f"  Words: {[(w['word'], w['start_ms'], w['end_ms']) for w in st['words']]}")
ttml = get_ttml(resp["id"])
assert "hello" in ttml and "world" in ttml and "test" in ttml
print("  PASSED")

# Test 2: Sentence-timed mode
print("\n=== TEST 2: Sentence-timed lyrics ===")
sentences = [
    {"text": "never gonna give", "start_ms": 0, "end_ms": 3000},
    {"text": "you up", "start_ms": 3000, "end_ms": 6000},
]
resp = upload(wav, "test.mp3", sentences=sentences)
st = get_status(resp["id"])
assert st["status"] == "completed", f"Failed: {st}"
assert len(st["words"]) == 5, f"Expected 5 words: {st['words']}"
print(f"  Words: {[(w['word'], w['start_ms'], w['end_ms']) for w in st['words']]}")
# Verify words are within sentence boundaries
# "never" (0-1000), "gonna" (1000-2000), "give" (2000-3000) - all within [0,3000]
# "you" (3000-4500), "up" (4500-6000) - all within [3000,6000]
first_sent_words = [w for w in st["words"] if w["start_ms"] < 3000]
second_sent_words = [w for w in st["words"] if w["start_ms"] >= 3000]
assert len(first_sent_words) == 3
assert len(second_sent_words) == 2
# All first-sentence words should be within [0, 3000]
for w in first_sent_words:
    assert 0 <= w["start_ms"] < 3000, f"Word {w['word']} starts outside first sentence"
    assert w["end_ms"] <= 3000, f"Word {w['word']} ends outside first sentence"
# All second-sentence words should be within [3000, 6000]
for w in second_sent_words:
    assert 3000 <= w["start_ms"], f"Word {w['word']} starts outside second sentence"
    assert w["end_ms"] <= 6000, f"Word {w['word']} ends outside second sentence"
ttml = get_ttml(resp["id"])
assert "never" in ttml and "gonna" in ttml and "give" in ttml
print("  PASSED - words correctly distributed within sentence boundaries")

# Test 3: Auto-detect mode (no lyrics)
print("\n=== TEST 3: Auto-detect (no lyrics) ===")
resp = upload(wav, "test.mp3")
st = get_status(resp["id"])
assert st["status"] == "completed", f"Failed: {st}"
print(f"  Status: {st['status']}, Words: {len(st.get('words', []))}")
print("  PASSED")

proc.terminate()
proc.wait()
print("\n✅ ALL 3 MODES TESTED SUCCESSFULLY")
