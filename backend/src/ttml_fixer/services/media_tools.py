"""Self-contained FFmpeg/FFprobe provisioning and metadata helpers."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()


class MediaToolsError(RuntimeError):
    """Raised when FFmpeg tooling cannot be made available."""


def _path_from_downloader(ffdl, name: str) -> str | None:
    try:
        value = ffdl.installed(name, return_path=True)
    except Exception:
        return None
    return str(value) if value else None


def ensure_media_tools() -> tuple[str, str]:
    """Return ``(ffmpeg, ffprobe)`` paths, downloading them when necessary.

    ``ffmpeg-downloader`` owns the binary cache and ``ffmpeg_downloader.add_path``
    makes that cache visible to FFmpeg consumers and yt-dlp for this process. The
    lock prevents concurrent candidate downloads from attempting installation
    more than once.
    """
    with _LOCK:
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if ffmpeg and ffprobe:
            return ffmpeg, ffprobe

        try:
            import ffmpeg_downloader as ffdl
        except ImportError as exc:
            raise MediaToolsError(
                "ffmpeg/ffprobe are not on PATH and ffmpeg-downloader is not installed"
            ) from exc

        # A previous install may already be cached outside PATH.
        try:
            ffdl.add_path()
        except Exception as exc:
            logger.debug("Could not add cached FFmpeg directory to PATH: %s", exc)
        ffmpeg = shutil.which("ffmpeg") or _path_from_downloader(ffdl, "ffmpeg")
        ffprobe = shutil.which("ffprobe") or _path_from_downloader(ffdl, "ffprobe")

        if not ffmpeg or not ffprobe:
            try:
                # The package's public module exposes paths and PATH handling;
                # its backend API performs the actual non-interactive install.
                from ffmpeg_downloader import _backend as backend

                build = backend.search(auto_select=True)
                if build is None:
                    raise MediaToolsError("ffmpeg-downloader found no FFmpeg build")
                files = backend.download(build)
                backend.install(*files)
                ffdl.add_path()
            except MediaToolsError:
                raise
            except Exception as exc:
                raise MediaToolsError(
                    f"ffmpeg-downloader could not install FFmpeg: {exc}"
                ) from exc
            ffmpeg = shutil.which("ffmpeg") or _path_from_downloader(ffdl, "ffmpeg")
            ffprobe = shutil.which("ffprobe") or _path_from_downloader(ffdl, "ffprobe")

        if not ffmpeg or not ffprobe:
            raise MediaToolsError(
                "ffmpeg-downloader completed without usable ffmpeg and ffprobe binaries"
            )
        logger.info("Using FFmpeg tools: ffmpeg=%s ffprobe=%s", ffmpeg, ffprobe)
        return str(ffmpeg), str(ffprobe)


def probe_duration(path: Path) -> float:
    """Read media duration through FFprobe after provisioning media tools.

    Keep FFprobe output as bytes until it reaches this module.  ffwrapy's
    subprocess reader relies on the Windows locale encoding, which can be
    cp1252 and fail on perfectly valid non-ASCII metadata emitted by FFprobe.
    The duration itself is ASCII, so decoding it with replacement semantics is
    both sufficient and immune to that locale mismatch.
    """
    _, ffprobe = ensure_media_tools()
    command = [
        str(ffprobe),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaToolsError(f"ffprobe timed out while probing {path}") from exc
    except OSError as exc:
        raise MediaToolsError(f"ffprobe could not probe {path}: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        detail = stderr or f"exit status {result.returncode}"
        raise MediaToolsError(f"ffprobe could not probe {path}: {detail}")

    raw_duration = result.stdout.decode("ascii", errors="replace").strip()
    try:
        value = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise MediaToolsError(f"ffprobe returned no duration for {path}") from exc
    if value <= 0:
        raise MediaToolsError(f"ffprobe returned an invalid duration for {path}")
    return value


__all__ = ["MediaToolsError", "ensure_media_tools", "probe_duration"]
