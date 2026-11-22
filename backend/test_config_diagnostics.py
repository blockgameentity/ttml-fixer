#!/usr/bin/env python3
"""Tests for the effective-config diagnostics and the CPU startup smoke.

The diagnostics must redact secret-looking values, distinguish the requested
device/configuration from the initialized worker state, and be reachable both
in-process and through ``python -m ttml_fixer.config`` without any network or
model download.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ttml_fixer import config


@pytest.fixture(autouse=True)
def _reset_worker_state():
    config.reset_worker_state()
    yield
    config.reset_worker_state()


def test_diagnostics_distinguishes_requested_from_initialized():
    env = {
        "TTML_FIXER_PROFILE": "homelab-cpu",
        "TTML_FIXER_CPU_BUDGET": "4",
    }
    report = config.diagnostics(env)
    assert report["requested"]["model_device"] == "cpu"
    assert report["effective"]["torch_intraop_threads"] == 4
    # Nothing has been initialized yet: requested != initialized.
    assert report["worker_state"]["torch_threads_initialized"] is False
    assert report["worker_state"]["torch_intraop_threads"] is None

    class _FakeTorch:
        def set_num_threads(self, n: int) -> None:
            pass

        def set_num_interop_threads(self, n: int) -> None:
            pass

    config.worker_startup(_FakeTorch(), dict(env))
    report = config.diagnostics(env)
    assert report["worker_state"]["torch_threads_initialized"] is True
    assert report["worker_state"]["torch_intraop_threads"] == 4
    assert report["requested"]["model_device"] == "cpu"


def test_diagnostics_redacts_secrets():
    env = {
        "TTML_FIXER_YTDLP_COOKIE_FILE": "C:/secrets/SUPERSECRET_COOKIES.txt",
        "TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER": "Edge:SUPERSECRET_PROFILE",
        "TTML_FIXER_API_TOKEN": "SUPERSECRET_TOKEN",
        "TTML_FIXER_FEEDBACK_PATH": "C:/secrets/SUPERSECRET_FEEDBACK.json",
        "YOUTUBE_COOKIES_FILE": "C:/secrets/SUPERSECRET_YT.txt",
        "TTML_FIXER_FORMATTER_MODE": "ranker",  # benign, stays visible
    }
    report = config.diagnostics(env)
    dumped = json.dumps(report, sort_keys=True)
    for secret in (
        "SUPERSECRET_COOKIES",
        "SUPERSECRET_PROFILE",
        "SUPERSECRET_TOKEN",
        "SUPERSECRET_FEEDBACK",
        "SUPERSECRET_YT",
    ):
        assert secret not in dumped, f"secret {secret!r} leaked into diagnostics"
    assert report["environment"]["TTML_FIXER_YTDLP_COOKIE_FILE"] == "<redacted>"
    assert report["environment"]["TTML_FIXER_API_TOKEN"] == "<redacted>"  # noqa: S105 # redaction assertion, not a credential
    assert report["environment"]["TTML_FIXER_FORMATTER_MODE"] == "ranker"
    assert report["secrets_redacted"] is True


def test_cli_outputs_json(monkeypatch):
    monkeypatch.setenv("TTML_FIXER_PROFILE", "homelab-cpu")
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", "C:/secrets/CLI_SECRET.txt")

    out = io.StringIO()
    assert config._cli(["--json"], stdout=out) == 0
    compact = json.loads(out.getvalue())
    assert compact["profile"] == config.PROFILE_HOMELAB_CPU
    assert "CLI_SECRET" not in out.getvalue()

    out = io.StringIO()
    assert config._cli([], stdout=out) == 0
    pretty = json.loads(out.getvalue())
    assert pretty["effective"] == compact["effective"]


def test_cli_help_exits_cleanly():
    with pytest.raises(SystemExit) as excinfo:
        config._cli(["--help"], stdout=io.StringIO())
    assert excinfo.value.code == 0


def test_module_startup_smoke_cpu_no_downloads():
    """`python -m ttml_fixer.config` starts on CPU and prints valid JSON.

    This is the R0 CPU startup/import smoke: the full package import chain
    (FastAPI app included) must work without model weights or network.
    """
    env = dict(os.environ)
    env.update(
        {
            "TTML_FIXER_MOCK_MODELS": "true",
            "TTML_FIXER_AUTO_DOWNLOAD": "false",
            "TTML_FIXER_PRELOAD_MODELS": "false",
            "TTML_FIXER_PROFILE": "homelab-cpu",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-m", "ttml_fixer.config", "--json"],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    report = json.loads(proc.stdout)
    assert report["profile"] == config.PROFILE_HOMELAB_CPU
    assert report["effective"]["model_device"] == "cpu"


def test_config_module_needs_no_native_libraries():
    """Loading config.py standalone must not import torch or numpy."""
    config_path = Path(config.__file__)
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('cfg_standalone', {str(config_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['cfg_standalone'] = mod  # dataclasses resolve via sys.modules\n"
        "spec.loader.exec_module(mod)\n"
        "assert 'torch' not in sys.modules, 'config import pulled torch'\n"
        "assert 'numpy' not in sys.modules, 'config import pulled numpy'\n"
        "print('stdlib-only ok')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "stdlib-only ok" in proc.stdout
