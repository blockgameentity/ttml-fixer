from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build_nuitka import build_command  # noqa: E402


def test_default_build_is_standalone_and_includes_runtime_packages():
    command = build_command(output_dir=Path("dist/test"))

    assert sys.executable == command[0]
    assert "--standalone" in command
    assert "--onefile" not in command
    assert "--include-package=ttml_fixer" in command
    assert "--include-package=qwen_asr" in command
    assert str(ROOT / "nuitka_entry.py") == command[-1]


def test_onefile_is_explicit_opt_in():
    command = build_command(onefile=True)

    assert "--onefile" in command
    assert "--standalone" not in command
