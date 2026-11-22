"""Model weight registry: knows every model the backend needs and downloads it.

The pipeline depends on four pieces of weights:

================  ==============================================================
name              model
================  ==============================================================
asr               Qwen/Qwen3-ASR-1.7B (HuggingFace snapshot)
aligner           Qwen/Qwen3-ForcedAligner-0.6B (HuggingFace snapshot)
mms_fa            torchaudio MMS_FA cross-check aligner (fb URL, torch hub cache)
demucs            torchaudio Hybrid Demucs stem separator (torchaudio URL)
================  ==============================================================

Historically each of these was fetched by hand (or silently downloaded at
first use by torchaudio / transformers). Now the backend owns the whole set:
on startup it downloads whatever is missing, and each service's ``load()``
waits for its model to be present before allocating. Downloads are
idempotent and resume-safe, and a per-model lock guarantees a model is never
fetched twice, even when a job races the startup downloader.

Line grouping requires no managed weight asset or external executable. The
optional learned boundary scorer is a small CPU XGBoost dependency.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from ..constants import (
    ALIGNER_MODEL_ID,
    ALIGNER_REQUIRED_FILES,
    ASR_MODEL_ID,
    ASR_REQUIRED_FILES,
    DEMUCS_CACHE_KEY,
    DEMUCS_URL,
    ENV_AUTO_DOWNLOAD,
    ENV_MOCK_MODELS,
    MIN_WEIGHT_BYTES,
    MMS_CACHE_FILENAME,
    MMS_FA_URL,
    env_bool,
)
from ..constants import DOWNLOAD_CHUNK_BYTES as CHUNK

logger = logging.getLogger(__name__)

#: Silence huggingface_hub's per-file progress bars in the server log; the
#: model status endpoint reports progress instead.
if not os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS"):
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


class ModelError(RuntimeError):
    """Raised when a required model cannot be downloaded."""


def mock_mode() -> bool:
    """Whether mock-model mode is active (call-time read).

    Read at call time rather than captured at import time so tests can toggle
    ``TTML_FIXER_MOCK_MODELS`` per test (with ``monkeypatch``) without baking
    one process-wide value into this module at import and leaking it into
    unrelated tests.
    """
    return env_bool(ENV_MOCK_MODELS, False)


def auto_download_enabled() -> bool:
    """Whether missing weights may be fetched automatically (call-time read).

    Same call-time reasoning as :func:`mock_mode` for
    ``TTML_FIXER_AUTO_DOWNLOAD``.
    """
    return env_bool(ENV_AUTO_DOWNLOAD, True)


def _torch_hub_dir() -> Path:
    import torch

    return Path(torch.hub.get_dir())


def _sane_size(path: Path, minimum: int = MIN_WEIGHT_BYTES) -> bool:
    """True when ``path`` exists and is plausibly a complete weight file.

    A download that was killed mid-transfer (torchaudio writes straight to the
    final path) can leave a stub behind; a 1 MiB floor catches those stubs
    while never rejecting a real checkpoint, the smallest of which is hundreds
    of MiB.
    """
    try:
        return path.exists() and path.stat().st_size > minimum
    except OSError:
        return False


def _hf_snapshot_present(repo_id: str, required: list[str]) -> bool:
    """True when every file in ``required`` is materialised in the HF cache.

    ``snapshot_download(local_files_only=True)`` cannot be trusted for this:
    it returns the snapshot directory even when the requested files are
    missing from it. Check the cache layout directly instead.
    """
    from huggingface_hub.constants import HF_HUB_CACHE

    snapshots = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    try:
        for snapshot in snapshots.glob("*"):
            if all((snapshot / f).exists() for f in required):
                return True
    except OSError:
        pass
    return False


def _hf_snapshot_download(repo_id: str, required: list[str], title: str) -> None:
    from huggingface_hub import snapshot_download

    logger.info("Downloading %s (%s)...", title, repo_id)
    snapshot_download(repo_id)
    if not _hf_snapshot_present(repo_id, required):
        raise ModelError(f"Download of {repo_id} completed but the weights are missing")


def _torchaudio_present(key: str, *, checkpoints: bool = False) -> bool:
    """True when a torchaudio/torch cached asset is on disk.

    ``key`` is the torchaudio asset key (e.g. ``models/hdemucs_high_trained.pt``)
    for :func:`torchaudio.utils._download_asset`, or a plain filename when
    ``checkpoints`` is set (matching ``torch.hub.load_state_dict_from_url``).
    """
    base = _torch_hub_dir()
    if checkpoints:
        return _sane_size(base / "checkpoints" / key)
    return _sane_size(base / "torchaudio" / key)


def _download_url(url: str, dest: Path, title: str) -> None:
    """Download ``url`` to ``dest`` with resume and atomic rename.

    The torchaudio URLs are plain file servers without resumable-hash checks,
    so a partial download is tracked in a ``.part`` file and resumed with a
    ``Range`` request. The file only appears at ``dest`` once fully received,
    and an interrupted transfer keeps its ``.part`` for the next attempt.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    scheme = urllib.parse.urlparse(url).scheme
    if scheme not in {"http", "https"}:
        raise ModelError(f"Downloading {title} failed: unsupported URL scheme {scheme!r}")
    try:
        existing = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        req = urllib.request.Request(url, headers=headers)  # noqa: S310 # scheme validated above
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 # scheme validated above
            mode = "ab" if (resp.status == 206 and existing) else "wb"
            with open(part, mode) as fh:
                while True:
                    block = resp.read(CHUNK)
                    if not block:
                        break
                    fh.write(block)
        shutil.move(str(part), str(dest))
        logger.info("Downloaded %s (%.1f MiB)", title, dest.stat().st_size / 1048576)
    except (urllib.error.URLError, OSError) as e:
        raise ModelError(f"Downloading {title} failed: {e}") from e


def _demucs_present() -> bool:
    return _torchaudio_present(DEMUCS_CACHE_KEY)


def _demucs_download() -> None:
    _download_url(DEMUCS_URL, _torch_hub_dir() / "torchaudio" / DEMUCS_CACHE_KEY, "Hybrid Demucs")


def _mms_present() -> bool:
    return _torchaudio_present(MMS_CACHE_FILENAME, checkpoints=True)


def _mms_download() -> None:
    _download_url(MMS_FA_URL, _torch_hub_dir() / "checkpoints" / MMS_CACHE_FILENAME, "MMS_FA")


class _Entry:
    def __init__(self, name: str, title: str, present: Callable[[], bool], download: Callable[[], None]):
        self.name = name
        self.title = title
        self.present = present
        self.download = download
        self.cond = threading.Condition()
        self.status = "pending"  # pending|downloading|downloaded|failed|disabled|mock
        self.error: str | None = None


_ENTRIES: dict[str, _Entry] = {
    "asr": _Entry("asr", "Qwen3-ASR-1.7B (transcription)", lambda: _hf_snapshot_present(ASR_MODEL_ID, ASR_REQUIRED_FILES), lambda: _hf_snapshot_download(ASR_MODEL_ID, ASR_REQUIRED_FILES, "Qwen3-ASR")),
    "aligner": _Entry("aligner", "Qwen3-ForcedAligner-0.6B (alignment)", lambda: _hf_snapshot_present(ALIGNER_MODEL_ID, ALIGNER_REQUIRED_FILES), lambda: _hf_snapshot_download(ALIGNER_MODEL_ID, ALIGNER_REQUIRED_FILES, "Qwen3-ForcedAligner")),
    "mms_fa": _Entry("mms_fa", "MMS_FA (cross-check aligner)", _mms_present, _mms_download),
    "demucs": _Entry("demucs", "Hybrid Demucs (vocal separation)", _demucs_present, _demucs_download),
}

_download_tasks: set[asyncio.Task] = set()


def status() -> list[dict]:
    """Snapshot of every model's download state, for the status endpoint."""
    out = []
    for name, entry in _ENTRIES.items():
        with entry.cond:
            state = entry.status
            error = entry.error
        if mock_mode():
            state = "mock"
        elif state == "pending":
            # Refresh cheaply: a model may have appeared on disk (a previous
            # run, a manual download) without this process ever fetching it.
            try:
                if entry.present():
                    state = "downloaded"
            except Exception:
                logger.debug("Presence check failed for %s", name, exc_info=True)
        out.append(
            {
                "name": name,
                "title": entry.title,
                "status": state,
                "error": error,
            }
        )
    return out


def ensure_present(name: str) -> None:
    """Block until model ``name`` is on disk; download it if needed.

    Safe to call from worker threads (the pipeline's model loads all run in
    threads). Idempotent and concurrency-safe: a per-model condition makes
    concurrent callers wait for the in-flight download instead of starting a
    second one, and a failed attempt is retried by the next caller.

    Raises:
        ModelError: If the model is missing and cannot be fetched (download
            disabled, network failure, disk error).
    """
    entry = _ENTRIES[name]
    if mock_mode():
        return

    with entry.cond:
        while True:
            if entry.status == "downloaded" or entry.present():
                entry.status = "downloaded"
                entry.error = None
                return
            if entry.status == "downloading":
                # Another thread is fetching it; wait for the outcome.
                entry.cond.wait()
                continue
            # A previous attempt may have failed (status "failed"); treat it
            # like "pending" and try again. Transient network errors are the
            # norm for multi-GiB downloads, so a retry on the next job is
            # friendlier than a permanently wedged stage.
            if not auto_download_enabled():
                raise ModelError(
                    f"Model {entry.title!r} is not downloaded and auto-download "
                    "is disabled (TTML_FIXER_AUTO_DOWNLOAD=false)."
                )
            entry.status = "downloading"
            entry.error = None
            break

    try:
        logger.info("Fetching model %s (%s)...", entry.name, entry.title)
        entry.download()
        with entry.cond:
            entry.status = "downloaded"
            entry.error = None
            entry.cond.notify_all()
        logger.info("Model %s ready.", entry.name)
    except Exception as e:
        with entry.cond:
            entry.status = "failed"
            entry.error = str(e)
            entry.cond.notify_all()
        raise ModelError(f"Failed to download model {entry.title!r}: {e}") from e


async def ensure_all() -> None:
    """Kick off downloads for every model that is not on disk yet.

    Runs each download in a worker thread so the event loop stays responsive,
    and is a no-op for models already present (or in mock mode). Failures are
    logged, not raised: a missing optional model degrades that stage later,
    and the status endpoint reports exactly what failed.
    """
    if mock_mode():
        return
    for name, entry in _ENTRIES.items():
        try:
            if entry.present():
                with entry.cond:
                    entry.status = "downloaded"
                continue
        except Exception:
            logger.debug("Presence check failed for %s", name, exc_info=True)
        if not auto_download_enabled():
            with entry.cond:
                entry.status = "disabled"
            logger.warning(
                "Model %s is missing and auto-download is disabled "
                "(TTML_FIXER_AUTO_DOWNLOAD=false); its stage will degrade.",
                entry.name,
            )
            continue

        task = asyncio.create_task(asyncio.to_thread(ensure_present, name))
        _download_tasks.add(task)
        task.add_done_callback(_download_tasks.discard)
        task.add_done_callback(
            lambda t, name=name: logger.error(  # noqa: B023 # bound for late callback use
                "Model %s download failed: %s", name, t.exception()
            )
            if not t.cancelled() and t.exception()
            else None
        )
