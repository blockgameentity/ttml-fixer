#!/usr/bin/env python3
"""Unit tests for services.model_registry.

Covers the parts of auto-download that matter and are cheap to test:
resumable URL downloads, the at-most-once concurrency guarantee, and the
disabled mode error. Real weight downloads are exercised by the running
backend, not here.

The download-coordination tests must run with mock mode *off* and
auto-download *on*, but the required suite command runs the whole test run
with ``TTML_FIXER_MOCK_MODELS=true TTML_FIXER_AUTO_DOWNLOAD=false``. These
tests therefore set both flags **per test** with ``monkeypatch`` (restored
automatically after each test) instead of mutating ``os.environ`` at module
import time, which both failed to override the suite environment and leaked
import-time state into other test modules depending on collection order.

Run via pytest (``uv run pytest test_model_registry.py``).
"""

import http.server
import os
import re
import socketserver
import threading
import uuid
from pathlib import Path

from ttml_fixer.services import model_registry

MODEL_ERROR = model_registry.ModelError


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves one file with real Range support (like the real model servers)."""

    payload = b""

    def do_GET(self):  # noqa: N802
        data = self.payload
        m = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
        if m:
            start = int(m.group(1))
            chunk = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            start = 0
            chunk = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, format: str, *args: object) -> None:  # quiet  # noqa: A002
        pass


def _serve_payload(payload: bytes, port: int = 0) -> tuple[socketserver.TCPServer, int]:
    _RangeHandler.payload = payload
    httpd = socketserver.TCPServer(("127.0.0.1", port), _RangeHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, int(httpd.server_address[1])


def _entry(name: str, present, download) -> None:
    model_registry._ENTRIES[name] = model_registry._Entry(name, "test", present, download)


def test_url_download_and_resume(tmp_path: Path):
    """A fresh download lands at dest; a partial .part resumes to the same bytes."""
    payload = os.urandom(1 << 20)  # 1 MiB
    httpd, port = _serve_payload(payload)
    try:
        dest = tmp_path / "model.pt"

        model_registry._download_url(f"http://127.0.0.1:{port}/model.pt", dest, "test model")
        assert dest.read_bytes() == payload, "full download differs"

        # Interrupt: simulate a partial transfer that never finished.
        dest.unlink()
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(payload[: 100 * 1024])
        model_registry._download_url(f"http://127.0.0.1:{port}/model.pt", dest, "test model")
        assert dest.read_bytes() == payload, "resumed download differs"
        assert not part.exists(), ".part should be renamed away on success"
    finally:
        httpd.shutdown()


def test_url_download_rejects_unsupported_scheme(tmp_path: Path):
    """file:// (and other non-http schemes) are refused before any read."""
    dest = tmp_path / "model.pt"
    try:
        model_registry._download_url(f"file:///{tmp_path}/other.pt", dest, "test model")
        raise AssertionError("expected ModelError")
    except MODEL_ERROR as e:
        assert "unsupported URL scheme" in str(e)
    assert not dest.exists()


def test_mock_mode_and_auto_download_are_read_at_call_time(monkeypatch):
    """Regression: the mode flags must be read when ensure_present runs.

    They used to be captured at import time, so the download-coordination
    tests below were unreachable under the suite's mandated
    ``TTML_FIXER_MOCK_MODELS=true`` environment no matter how the tests were
    arranged.
    """
    calls = {"n": 0}
    name = "test_" + uuid.uuid4().hex[:8]
    _entry(name, lambda: False, lambda: calls.__setitem__("n", calls["n"] + 1))
    try:
        monkeypatch.setenv("TTML_FIXER_MOCK_MODELS", "true")
        monkeypatch.setenv("TTML_FIXER_AUTO_DOWNLOAD", "true")
        model_registry.ensure_present(name)
        assert calls["n"] == 0, "mock mode must skip downloads"
        assert model_registry.mock_mode() is True

        monkeypatch.setenv("TTML_FIXER_MOCK_MODELS", "false")
        assert model_registry.mock_mode() is False
        model_registry.ensure_present(name)
        assert calls["n"] == 1, "mock mode off must download"
    finally:
        del model_registry._ENTRIES[name]


def test_concurrent_ensure_fetches_once(monkeypatch):
    """Two threads racing for the same missing model download it exactly once."""
    monkeypatch.setenv("TTML_FIXER_MOCK_MODELS", "false")
    monkeypatch.setenv("TTML_FIXER_AUTO_DOWNLOAD", "true")
    calls = {"n": 0}
    lock = threading.Lock()

    def slow_download():
        with lock:
            calls["n"] += 1
        threading.Event().wait(0.2)

    def present() -> bool:
        return False

    name = "test_" + uuid.uuid4().hex[:8]
    _entry(name, present, slow_download)
    try:
        threads = [
            threading.Thread(target=model_registry.ensure_present, args=(name,))
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert calls["n"] == 1, f"downloaded {calls['n']} times, expected 1"
        entry = model_registry._ENTRIES[name]
        assert entry.status == "downloaded", entry.status
    finally:
        del model_registry._ENTRIES[name]


def test_disabled_mode_raises(monkeypatch):
    """With auto-download off, a missing model raises instead of degrading."""
    monkeypatch.setenv("TTML_FIXER_MOCK_MODELS", "false")
    monkeypatch.setenv("TTML_FIXER_AUTO_DOWNLOAD", "false")
    name = "test_" + uuid.uuid4().hex[:8]
    _entry(name, lambda: False, lambda: None)
    try:
        try:
            model_registry.ensure_present(name)
            raise AssertionError("expected ModelError")
        except MODEL_ERROR as e:
            assert "auto-download is disabled" in str(e)
        entry = model_registry._ENTRIES[name]
        assert entry.status == "pending", "disabled models stay pending"
    finally:
        del model_registry._ENTRIES[name]


def test_failed_download_retries(monkeypatch):
    """A failed fetch is reported, and the next caller tries again."""
    monkeypatch.setenv("TTML_FIXER_MOCK_MODELS", "false")
    monkeypatch.setenv("TTML_FIXER_AUTO_DOWNLOAD", "true")
    attempts = {"n": 0}

    def flaky_download():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OSError("boom")

    def present() -> bool:
        return attempts["n"] >= 2

    name = "test_" + uuid.uuid4().hex[:8]
    _entry(name, present, flaky_download)
    try:
        try:
            model_registry.ensure_present(name)
            raise AssertionError("expected ModelError on first attempt")
        except MODEL_ERROR:
            pass
        assert model_registry._ENTRIES[name].status == "failed"
        model_registry.ensure_present(name)  # second caller retries and succeeds
        assert model_registry._ENTRIES[name].status == "downloaded"
        assert attempts["n"] == 2
    finally:
        del model_registry._ENTRIES[name]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
