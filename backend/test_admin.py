"""Admin CLI and package-export compatibility (roadmap R2.5) — offline tests.

* ``python -m ttml_fixer.admin --help`` and the maintenance subcommands work
  against a temporary database;
* the admin path (and ``python -m ttml_fixer.config``) never imports torch —
  proven in-process and in subprocesses with ``test_support.guard`` armed;
* the slimmed lazy ``ttml_fixer/__init__`` keeps both legacy app exports
  working: ``from ttml_fixer import app`` and ``ttml_fixer.main:app``;
* state paths/limits resolve from ``ttml_fixer.config``;
* admin output never leaks secrets.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_support.guard import guard_offline

# Every test in this module must run offline in the parent process.
pytestmark = pytest.mark.usefixtures("offline_guard")

SRC_DIR = Path(__file__).resolve().parent / "src"
BACKEND_DIR = Path(__file__).resolve().parent


def _schema_version() -> int:
    """Current schema version from the real db module (versioned migrations).

    Tests assert against the shared constant instead of a hardcoded number so
    a new migration step updates one source of truth (see test_job_store.py).
    """
    from test_support import loader

    return int(loader.load_service("db").SCHEMA_VERSION)


def _run_python(code: str, timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
    """Run a short python program in a fresh interpreter (venv python)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SRC_DIR), str(BACKEND_DIR), env.get("PYTHONPATH", "")]
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _run_module(*args: str, timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SRC_DIR), str(BACKEND_DIR), env.get("PYTHONPATH", "")]
    )
    return subprocess.run(
        [sys.executable, "-m", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _load_admin_fresh():
    """Load the real admin.py source under a private module name."""
    path = SRC_DIR / "ttml_fixer" / "admin.py"
    spec = importlib.util.spec_from_file_location("_admin_fresh", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_job_store():
    from test_support import loader

    return loader.load_service("job_store")


@pytest.fixture()
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "jobs.sqlite3")


# ---------------------------------------------------------------------------
# CLI entry points
# ---------------------------------------------------------------------------


def test_admin_module_help_works():
    result = _run_module("ttml_fixer.admin", "--help")
    assert result.returncode == 0, result.stderr
    for word in ("status", "jobs", "reconcile", "prune", "migrate"):
        assert word in result.stdout


def test_admin_cli_subcommands_run_in_a_fresh_process(db_path: str):
    result = _run_module("ttml_fixer.admin", "--db", db_path, "--json", "status")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema_version"] == _schema_version()
    assert payload["db_path"] == db_path
    assert payload["counts"]["totals"]["jobs"] == 0


def test_admin_help_and_config_cli_never_import_torch():
    """`-m ttml_fixer.admin` and `-m ttml_fixer.config` stay torch-free.

    The subprocess arms ``test_support.guard.guard_offline`` before touching
    the package, so importing a model stack raises immediately.
    """
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(BACKEND_DIR)!r})\n"
        "from test_support.guard import guard_offline\n"
        "with guard_offline():\n"
        "    import ttml_fixer.admin as admin\n"
        "    import ttml_fixer.config as config\n"
        "    try:\n"
        "        admin.main(['--help'], stdout=sys.stdout)\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code == 0\n"
        f"    config._cli(['--json'], stdout=sys.stdout)\n"
        "assert 'torch' not in sys.modules, sorted(sys.modules)\n"
        "print('ADMIN-CONFIG-TORCH-FREE-OK')\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr
    assert "ADMIN-CONFIG-TORCH-FREE-OK" in result.stdout


def test_admin_source_loads_under_offline_guard_in_process(tmp_path: Path):
    """Fresh admin module + full command run with the import blocker armed."""
    with guard_offline():
        admin = _load_admin_fresh()
        out = io.StringIO()
        code = admin.main(["--db", str(tmp_path / "jobs.sqlite3"), "--json", "status"], stdout=out)
    assert code == 0
    payload = json.loads(out.getvalue())
    assert payload["schema_version"] == _schema_version()


# ---------------------------------------------------------------------------
# Legacy app exports keep working after the lazy __init__ slimming
# ---------------------------------------------------------------------------


def test_from_package_import_app_still_works():
    result = _run_python(
        "from ttml_fixer import app\n"
        "import ttml_fixer\n"
        "assert ttml_fixer.app is app\n"
        "print('APP-IMPORT-OK')\n"
    )
    assert result.returncode == 0, result.stderr
    assert "APP-IMPORT-OK" in result.stdout


def test_main_module_app_export_still_works():
    """``uvicorn ttml_fixer.main:app`` resolves exactly this object."""
    result = _run_python(
        "import importlib\n"
        "module = importlib.import_module('ttml_fixer.main')\n"
        "app = module.app\n"
        "assert any(getattr(r, 'path', '') == '/health' for r in app.routes)\n"
        "print('MAIN-APP-OK')\n"
    )
    assert result.returncode == 0, result.stderr
    assert "MAIN-APP-OK" in result.stdout


# ---------------------------------------------------------------------------
# Maintenance/status behaviour (in-process CLI surface)
# ---------------------------------------------------------------------------


def test_migrate_and_status(db_path: str):
    admin = _load_admin_fresh()
    out = io.StringIO()
    assert admin.main(["--db", db_path, "--json", "migrate"], stdout=out) == 0
    assert json.loads(out.getvalue())["migrated"] is True

    out = io.StringIO()
    assert admin.main(["--db", db_path, "--json", "status"], stdout=out) == 0
    payload = json.loads(out.getvalue())
    assert payload["schema_version"] == _schema_version()
    assert set(payload["limits"]) >= {
        "lease_ttl_s",
        "work_max_attempts",
        "worker_lock_ttl_s",
        "artifact_sweep_grace_s",
    }


def test_jobs_listing_and_owner_filter(db_path: str):
    js = _load_job_store()
    admin = _load_admin_fresh()
    store = js.JobStore(db_path)
    try:
        mine = store.admit_job(owner="alice", work_key="wk-a")
        store.admit_job(owner="bob", work_key="wk-b")
    finally:
        store.close()

    out = io.StringIO()
    assert admin.main(["--db", db_path, "--json", "jobs"], stdout=out) == 0
    rows = json.loads(out.getvalue())
    assert len(rows) == 2

    out = io.StringIO()
    assert admin.main(["--db", db_path, "--json", "jobs", "--owner", "alice"], stdout=out) == 0
    rows = json.loads(out.getvalue())
    assert [row["id"] for row in rows] == [mine.job_id]

    out = io.StringIO()
    assert admin.main(["--db", db_path, "jobs"], stdout=out) == 0
    assert "2 job(s)" in out.getvalue()

    with pytest.raises(SystemExit):  # argparse error for a bad public status
        admin.main(["--db", db_path, "jobs", "--status", "bogus"], stdout=io.StringIO())


def test_job_show_and_not_found(db_path: str):
    js = _load_job_store()
    admin = _load_admin_fresh()
    store = js.JobStore(db_path)
    try:
        admission = store.admit_job(owner="alice", work_key="wk")
    finally:
        store.close()

    out = io.StringIO()
    assert admin.main(["--db", db_path, "--json", "job", admission.job_id], stdout=out) == 0
    payload = json.loads(out.getvalue())
    assert payload["id"] == admission.job_id
    assert payload["owner"] == "alice"

    out = io.StringIO()
    assert admin.main(["--db", db_path, "job", "nope"], stdout=out) == 1
    assert "not found" in out.getvalue()


def test_reconcile_and_prune_commands(db_path: str):
    js = _load_job_store()
    admin = _load_admin_fresh()
    store = js.JobStore(db_path, clock=lambda: 1000.0, sweep_grace_s=10)
    try:
        store.admit_job(owner="alice", work_key="wk")
        store.register_artifact(js.ArtifactRef("art-x", "objects/xx/yy", "0" * 64, 5))
    finally:
        store.close()

    out = io.StringIO()
    code = admin.main(
        ["--db", db_path, "--json", "reconcile", "--now", "1005", "--dry-run"],
        stdout=out,
    )
    assert code == 0
    assert "total_changes" in json.loads(out.getvalue())

    out = io.StringIO()
    code = admin.main(
        ["--db", db_path, "--json", "prune", "--now", "1020", "--grace", "10"],
        stdout=out,
    )
    assert code == 0
    payload = json.loads(out.getvalue())
    assert [ref["id"] for ref in payload["sweepable_artifacts"]] == ["art-x"]


def test_admin_output_never_leaks_secrets(db_path: str):
    js = _load_job_store()
    admin = _load_admin_fresh()
    store = js.JobStore(db_path)
    try:
        admission = store.admit_job(owner="alice", work_key="wk")
        store.acquire_worker_lock("w1")
        claim = store.claim_next(worker="w1")
        assert claim is not None
        store.fail_work(
            claim.work_id,
            claim.fencing_generation,
            error="download failed: token=LEAKEDSECRET99 password=hunter2",
        )
    finally:
        store.close()

    out = io.StringIO()
    assert admin.main(["--db", db_path, "--json", "job", admission.job_id], stdout=out) == 0
    text = out.getvalue()
    assert "LEAKEDSECRET99" not in text
    assert "hunter2" not in text
    assert "<redacted>" in text


# ---------------------------------------------------------------------------
# State paths and limits come from config
# ---------------------------------------------------------------------------


def test_state_paths_follow_configured_state_dir(tmp_path: Path, monkeypatch):
    from ttml_fixer import config

    state = tmp_path / "state-root"
    monkeypatch.setenv("TTML_FIXER_STATE_DIR", str(state))
    paths = config.resolve_state_paths()
    assert paths["state_dir"] == str(state)
    assert paths["db_path"] == str(state / "jobs.sqlite3")
    assert paths["spool_dir"] == str(state / "spool")
    # Explicit overrides win over the derived paths.
    monkeypatch.setenv("TTML_FIXER_DB_PATH", str(tmp_path / "other.sqlite3"))
    paths = config.resolve_state_paths()
    assert paths["db_path"] == str(tmp_path / "other.sqlite3")
    assert paths["spool_dir"] == str(state / "spool")


def test_state_path_defaults_are_expanded(tmp_path: Path, monkeypatch):
    from ttml_fixer import config

    monkeypatch.delenv("TTML_FIXER_STATE_DIR", raising=False)
    monkeypatch.delenv("TTML_FIXER_DB_PATH", raising=False)
    monkeypatch.delenv("TTML_FIXER_SPOOL_DIR", raising=False)
    paths = config.resolve_state_paths()
    assert "~" not in paths["db_path"]
    assert paths["db_path"].endswith("jobs.sqlite3")
    assert paths["spool_dir"].endswith("spool")


def test_store_limits_resolve_from_config_in_admin(db_path: str, monkeypatch):
    monkeypatch.setenv("TTML_FIXER_WORK_MAX_ATTEMPTS", "4")
    monkeypatch.setenv("TTML_FIXER_LEASE_TTL_S", "99")
    admin = _load_admin_fresh()
    out = io.StringIO()
    assert admin.main(["--db", db_path, "--json", "status"], stdout=out) == 0
    limits = json.loads(out.getvalue())["limits"]
    assert limits["work_max_attempts"] == 4
    assert limits["lease_ttl_s"] == 99.0
