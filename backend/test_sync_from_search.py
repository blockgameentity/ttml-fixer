"""End-to-end test of /api/sync-from-search with a real yt-dlp download.

This validates the entire auto-sync path the Spicetify plugin uses:
  1. POST /api/sync-from-search with title, artist, album, URI + duration
  2. yt-dlp searches YouTube Music and downloads the audio
  3. ffprobe verifies the duration matches
  4. The pipeline runs (vocal separation → alignment → TTML)
  5. GET /api/status/{id} reaches 'completed'
  6. GET /api/download/{id} returns valid TTML XML

We use the repo's own song ("Boy Toy" by "her favorite band"). Mock models are
disabled so we test the real alignment — but we skip if CUDA is unavailable
because the real models need a GPU.

Run: uv run python test_sync_from_search.py
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, "src")

import torch

if not torch.cuda.is_available():
    if __name__ != "__main__":
        import pytest

        pytest.skip("no CUDA, cannot test real models", allow_module_level=True)
    print("[SKIP] no CUDA, cannot test real models")
    raise SystemExit(0)

import httpx

BACKEND = "http://127.0.0.1:8765"
SPOTIFY_URI = "spotify:track:026QBuhSPKQn1hJr3OpcAn"
DURATION_MS = 104500  # the real Boy Toy duration


def main() -> int:
    import os
    import signal
    import subprocess

    # Start the backend with real models.
    env = dict(os.environ)
    env["TTML_FIXER_MOCK_MODELS"] = "false"
    proc = subprocess.Popen(
        ["uv", "run", "uvicorn", "ttml_fixer.main:app",
         "--host", "127.0.0.1", "--port", "8765", "--log-level", "info"],
        env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        # Wait for health.
        for _ in range(30):
            time.sleep(1)
            try:
                r = httpx.get(f"{BACKEND}/health", timeout=2)
                if r.status_code == 200:
                    break
            except Exception:
                pass
        else:
            print("[FAIL] backend did not start")
            return 1

        # Step 1: POST sync-from-search.
        print("POST /api/sync-from-search ...")
        r = httpx.post(
            f"{BACKEND}/api/sync-from-search",
            json={
                "title": "Boy Toy",
                "artist": "her favorite band",
                "album": "Boy Toy",
                "duration_ms": DURATION_MS,
                "spotify_uri": SPOTIFY_URI,
            },
            timeout=30,
        )
        if r.status_code != 200:
            print(f"[FAIL] status {r.status_code}: {r.text[:300]}")
            return 1
        job_id = r.json()["id"]
        print(f"  job_id={job_id}")

        # Step 2: Poll until terminal.
        deadline = time.time() + 600  # 10 minutes for download + align
        last_status = ""
        while time.time() < deadline:
            time.sleep(3)
            r = httpx.get(f"{BACKEND}/api/status/{job_id}", timeout=5)
            if r.status_code != 200:
                continue
            data = r.json()
            status = data["status"]
            if status != last_status:
                print(f"  status: {status}")
                last_status = status
            if status == "completed":
                break
            if status == "failed":
                print(f"[FAIL] backend failed: {data.get('error', '?')}")
                return 1
        else:
            print("[FAIL] timed out waiting for completion")
            return 1

        # Step 3: Download TTML.
        r = httpx.get(f"{BACKEND}/api/download/{job_id}", timeout=10)
        if r.status_code != 200:
            print(f"[FAIL] download status {r.status_code}")
            return 1
        ttml = r.text
        print(f"  TTML length: {len(ttml)} chars")

        # Step 4: Validate TTML structure.
        if "<?xml" not in ttml or "<tt " not in ttml:
            print("[FAIL] TTML missing XML header or <tt> root")
            return 1
        if "<span" not in ttml:
            print("[FAIL] TTML has no <span> elements (no word timings)")
            return 1
        span_count = ttml.count("<span")
        print(f"  <span> count: {span_count}")
        if span_count < 10:
            print("[FAIL] too few spans — alignment likely failed")
            return 1

        # Check the status response had word timings.
        status_data = httpx.get(f"{BACKEND}/api/status/{job_id}", timeout=5).json()
        words = status_data.get("words") or []
        print(f"  word count: {len(words)}")
        if len(words) < 10:
            print("[FAIL] too few words in status response")
            return 1
        # Verify at least some timings are non-uniform (real alignment, not even distribute).
        starts = [w["start_ms"] for w in words]
        deltas = [starts[i+1] - starts[i] for i in range(len(starts)-1)]
        if len(set(deltas)) <= 2:
            print("[FAIL] uniform word spacing — alignment fell back to heuristic")
            return 1

        print("[PASS] /api/sync-from-search end-to-end: download → verify → align → TTML")
        return 0
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
