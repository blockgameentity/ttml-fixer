"""Build the backend as an optional Nuitka standalone application.

The default build is standalone rather than onefile. A standalone directory is
much easier to debug with Torch, torchaudio, FFmpeg, and CUDA DLLs. Use
``--onefile`` only after validating the standalone artifact on the target host.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENTRYPOINT = ROOT / "nuitka_entry.py"
DEFAULT_OUTPUT = ROOT / "dist" / "nuitka"
INCLUDED_PACKAGES = (
    "ttml_fixer",
    "qwen_asr",
    "transformers",
    "accelerate",
    "torchaudio",
    "av",
    "librosa",
    "soundfile",
)


def build_command(*, output_dir: Path = DEFAULT_OUTPUT, onefile: bool = False) -> list[str]:
    """Return the deterministic Nuitka command used by the wrappers and tests."""
    mode = "--onefile" if onefile else "--standalone"
    command = [
        sys.executable,
        "-m",
        "nuitka",
        mode,
        "--follow-imports",
        f"--output-dir={output_dir}",
        "--include-package-data=ttml_fixer",
    ]
    command.extend(f"--include-package={package}" for package in INCLUDED_PACKAGES)
    command.append(str(ENTRYPOINT))
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the optional Nuitka backend")
    parser.add_argument("--onefile", action="store_true", help="also bundle the standalone directory into one file")
    parser.add_argument("--clean", action="store_true", help="remove the previous Nuitka output before compiling")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    if importlib.util.find_spec("nuitka") is None:
        print("Nuitka is not installed. Run: uv sync --group nuitka", file=sys.stderr)
        return 2
    if shutil.which("ffmpeg") is None:
        print("warning: ffmpeg is not on PATH; runtime download provisioning remains available", file=sys.stderr)
    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    command = build_command(output_dir=args.output_dir, onefile=args.onefile)
    print("Running:", " ".join(command))
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
