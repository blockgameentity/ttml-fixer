from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def _command(*args: str, cwd: Path | None = None) -> str | None:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=5, cwd=cwd)
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def git_metadata(root: Path) -> dict[str, Any]:
    sha = _command("git", "rev-parse", "HEAD", cwd=root)
    status = _command("git", "status", "--porcelain", cwd=root) or ""
    diff = _command("git", "diff", "--binary", "HEAD", cwd=root) or ""
    staged = _command("git", "diff", "--binary", "--cached", cwd=root) or ""
    return {
        "sha": sha or "unknown",
        "dirty": bool(status),
        "dirty_diff_hash": hashlib.sha256((diff + staged).encode()).hexdigest(),
        "status_hash": hashlib.sha256(status.encode()).hexdigest(),
        "root": str(root),
    }


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    distributions = {
        "torch": "torch",
        "torchaudio": "torchaudio",
        "qwen_asr": "qwen-asr",
        "librosa": "librosa",
        "numpy": "numpy",
        "transformers": "transformers",
        "accelerate": "accelerate",
    }
    for name, distribution in distributions.items():
        try:
            versions[name] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    ffmpeg = _command("ffmpeg", "-version")
    if ffmpeg:
        versions["ffmpeg"] = ffmpeg.splitlines()[0]
    return versions


def model_metadata() -> dict[str, Any]:
    """Capture model identity fields without inspecting or downloading model files."""
    metadata: dict[str, Any] = {}
    raw = os.environ.get("TTML_FIXER_MODEL_METADATA_JSON")
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                metadata["declared"] = parsed
        except json.JSONDecodeError:
            metadata["declared_error"] = "TTML_FIXER_MODEL_METADATA_JSON is not valid JSON"
    prefixes = {
        "primary": "TTML_FIXER_MODEL",
        "separator": "TTML_FIXER_SEPARATOR_MODEL",
        "tokenizer": "TTML_FIXER_TOKENIZER",
        "pronunciation": "TTML_FIXER_PRONUNCIATION",
    }
    suffixes = {"REPO": "repository", "REVISION": "revision", "FILE_HASH": "file_hash", "DTYPE": "dtype", "RUNTIME": "runtime"}
    for role, prefix in prefixes.items():
        entry = {
            output: os.environ[f"{prefix}_{suffix}"]
            for suffix, output in suffixes.items()
            if os.environ.get(f"{prefix}_{suffix}")
        }
        if entry:
            metadata[role] = entry
    return metadata


def runtime_metadata() -> dict[str, Any]:
    runtime: dict[str, Any] = {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "os": os.name,
    }
    cuda_version = _command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
    if cuda_version:
        runtime["nvidia_driver"] = cuda_version.splitlines()[0].strip()
    try:
        import torch  # type: ignore

        runtime.update({
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "torch_cuda_version": getattr(torch.version, "cuda", None),
            "torch_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        })
    except Exception:
        runtime["torch_cuda_available"] = "unavailable"
    return runtime


def capture_environment(root: Path | None = None) -> dict[str, Any]:
    root = root or Path.cwd()
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "os": os.name,
        "git": git_metadata(root),
        "ttml_fixer_env": {
            key: value for key, value in sorted(os.environ.items())
            if key.startswith("TTML_FIXER_")
        },
        "packages": package_versions(),
        "deterministic": {
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "torch_deterministic": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "seed": os.environ.get("TTML_FIXER_SEED") or os.environ.get("SEED"),
        },
        "runtime": runtime_metadata(),
        "models": model_metadata(),
        "command": list(sys.argv),
    }


def hash_manifest(manifest: Any) -> str:
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()
