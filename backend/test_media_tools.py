from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

from ttml_fixer.services import media_tools


def test_existing_ffmpeg_paths_are_reused(monkeypatch):
    monkeypatch.setattr(
        media_tools.shutil,
        "which",
        lambda name: f"/tools/{name}",
    )
    assert media_tools.ensure_media_tools() == ("/tools/ffmpeg", "/tools/ffprobe")


def test_missing_ffmpeg_is_installed_through_ffmpeg_downloader(monkeypatch):
    state = {"installed": False, "install_calls": 0}

    def which(name):
        return f"/cache/{name}" if state["installed"] else None

    fake_ffdl = types.ModuleType("ffmpeg_downloader")
    fake_ffdl.installed = lambda name, return_path=False: (
        f"/cache/{name}" if state["installed"] else None
    )
    fake_ffdl.add_path = lambda: None

    fake_backend = types.ModuleType("ffmpeg_downloader._backend")

    def search(auto_select=False):
        assert auto_select
        return "build"

    def download(build):
        assert build == "build"
        return ["ffmpeg.zip"]

    def install(*files):
        assert files == ("ffmpeg.zip",)
        state["installed"] = True
        state["install_calls"] += 1

    fake_backend.search = search
    fake_backend.download = download
    fake_backend.install = install

    monkeypatch.setattr(media_tools.shutil, "which", which)
    monkeypatch.setitem(sys.modules, "ffmpeg_downloader", fake_ffdl)
    monkeypatch.setitem(sys.modules, "ffmpeg_downloader._backend", fake_backend)

    assert media_tools.ensure_media_tools() == ("/cache/ffmpeg", "/cache/ffprobe")
    assert state["install_calls"] == 1


def test_probe_duration_uses_byte_safe_ffprobe(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(media_tools, "ensure_media_tools", lambda: ("ffmpeg", "ffprobe"))
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, b"12.5\n", b"\x8f metadata")

    monkeypatch.setattr(media_tools.subprocess, "run", fake_run)

    assert media_tools.probe_duration(tmp_path / "song.wav") == 12.5
    assert calls[0][1]["stdout"] is subprocess.PIPE
    assert calls[0][1]["stderr"] is subprocess.PIPE
    assert calls[0][1]["check"] is False
    assert calls[0][0][-1] == str(tmp_path / "song.wav")


def test_probe_duration_rejects_invalid_output_without_decode_error(
    monkeypatch, tmp_path: Path,
):
    monkeypatch.setattr(media_tools, "ensure_media_tools", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(
        media_tools.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, b"N/A\n", b"\x8f metadata"
        ),
    )

    with pytest.raises(media_tools.MediaToolsError, match="ffprobe returned no duration"):
        media_tools.probe_duration(tmp_path / "corrupt-409.wav")
