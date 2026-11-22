"""R4 API-side isolation tests — config, headroom interlock, enqueue-only.

Complements ``test_worker_api_isolation.py`` (fresh-process startup proof)
with in-process contract tests for the API-owned pieces:

* ``TTML_FIXER_EXECUTION_MODE`` resolution (legacy ``in_process`` default,
  validated ``worker`` opt-in) and the derived worker-state path;
* :func:`ttml_fixer.config.read_worker_state` freshness (bounded by
  ``worker_lock_ttl_s``), alias normalisation, and offline tolerance;
* the admission headroom interlock: only a *fresh explicit* unsafe report
  (unsafe state, failed memory/disk safety, or disk free below the reserve)
  rejects with the existing 503 ``insufficient_capacity`` shape — a missing
  or stale worker never blocks durable enqueue;
* worker-mode submission is enqueue-only for search too (no dispatcher, no
  pipeline/download calls, work stays durably queued), while the legacy
  in-process mode keeps dispatching;
* legacy health / model-status contracts survive in in-process mode, and
  the worker-mode branches answer from persisted state only.

Everything is offline and deterministic: fake clocks, temporary state
dirs, scripted pipeline/download fakes from ``test_submission``.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_submission import (  # noqa: E402
    DownloadFake,
    FakeSettings,
    PipelineFake,
    ValidationStub,
    _build,
    run,
)
from test_support import clock as clock_mod  # noqa: E402
from ttml_fixer import config  # noqa: E402
from ttml_fixer.services import admission as admission_mod  # noqa: E402
from ttml_fixer.services import submission  # noqa: E402


def _state_payload(**overrides):
    payload = {
        "schema_version": 1,
        "state": "ready",
        "heartbeat_at": 1000.0,
        "worker_id": "worker-a",
        "active_work_id": None,
        "memory_rss_bytes": 1234,
        "memory_safe": True,
        "disk_free_bytes": 10 * 1024**3,
        "disk_safe": True,
        "last_error_code": None,
    }
    payload.update(overrides)
    return payload


def _write_state(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "worker-state.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Config: execution mode + worker-state path
# ---------------------------------------------------------------------------


def test_execution_mode_defaults_to_legacy_in_process_in_both_profiles():
    for env in ({}, {"TTML_FIXER_PROFILE": "homelab-cpu"}):
        resolved = config.resolve_settings(env, cpu_budget=12)
        assert resolved.execution_mode == "in_process"
    assert config.resolve_settings(
        {"TTML_FIXER_EXECUTION_MODE": "worker"}, cpu_budget=12
    ).execution_mode == "worker"
    with pytest.raises(config.ConfigError):
        config.resolve_settings(
            {"TTML_FIXER_EXECUTION_MODE": "spawn"}, cpu_budget=12
        )


def test_worker_state_path_follows_state_dir(tmp_path):
    env = {"TTML_FIXER_STATE_DIR": str(tmp_path / "state")}
    paths = config.resolve_state_paths(env)
    assert paths["worker_state_path"] == str(tmp_path / "state" / "worker-state.json")
    assert config.worker_state_path(env) == tmp_path / "state" / "worker-state.json"


# ---------------------------------------------------------------------------
# Config: persisted worker-state reader
# ---------------------------------------------------------------------------


def test_read_worker_state_uses_worker_lock_ttl_as_freshness_bound(tmp_path):
    env = {
        "TTML_FIXER_STATE_DIR": str(tmp_path),
        "TTML_FIXER_WORKER_LOCK_TTL_S": "20",
    }
    _write_state(tmp_path, _state_payload())
    assert config.read_worker_state(env, now=1019.0)["state"] == "ready"
    stale = config.read_worker_state(env, now=1021.0)
    assert stale["state"] == "offline"
    assert stale["age_s"] is None
    assert stale["worker_id"] is None


def test_read_worker_state_normalises_writer_aliases(tmp_path):
    env = {"TTML_FIXER_STATE_DIR": str(tmp_path)}
    for written, expected in (
        ("idle", "ready"),
        ("waiting-for-models", "waiting_for_models"),
        ("resource-limited", "unsafe"),
        ("busy", "busy"),
    ):
        _write_state(tmp_path, _state_payload(state=written))
        view = config.read_worker_state(env, now=1001.0)
        assert view["state"] == expected, written
        assert view["age_s"] == 1.0


def test_read_worker_state_tolerates_malformed_documents(tmp_path):
    env = {"TTML_FIXER_STATE_DIR": str(tmp_path)}
    path = tmp_path / "worker-state.json"
    for document in (
        "not json",
        json.dumps({"schema_version": 2, "state": "ready", "heartbeat_at": 1}),
        json.dumps(_state_payload(state="teleporting")),
        json.dumps(_state_payload(heartbeat_at="yesterday")),
        json.dumps(_state_payload(memory_safe="yes")),
    ):
        path.write_text(document, encoding="utf-8")
        assert config.read_worker_state(env, now=1000.0)["state"] == "offline"


# ---------------------------------------------------------------------------
# Admission: headroom interlock
# ---------------------------------------------------------------------------


def _controller(**settings_overrides):
    settings = SimpleNamespace(
        max_active_per_principal=3,
        max_queued_work=100,
        max_subscribers=1000,
        max_upload_bytes=1024 * 1024,
        disk_reserve_bytes=settings_overrides.pop("disk_reserve_bytes", 5000),
        **settings_overrides,
    )
    # require_worker_headroom touches no store/artifact state.
    return admission_mod.AdmissionController(
        cast(Any, None), None, settings=settings
    )


def test_headroom_allows_missing_stale_and_starting_workers():
    controller = _controller()
    controller.require_worker_headroom({"state": "offline"})  # must not raise
    controller.require_worker_headroom({})  # missing document view
    # A starting worker still carries pre-check safety defaults.
    controller.require_worker_headroom(
        _state_payload(state="starting", memory_safe=False, disk_safe=False,
                       disk_free_bytes=None)
    )
    controller.require_worker_headroom(_state_payload(state="ready"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"state": "unsafe"},
        {"state": "ready", "memory_safe": False},
        {"state": "busy", "disk_safe": False},
        {"state": "waiting_for_models", "memory_safe": False},
        {"state": "ready", "disk_free_bytes": 4999},  # below the 5000 reserve
    ],
)
def test_headroom_rejects_fresh_unsafe_reports_with_existing_503_shape(overrides):
    controller = _controller()
    with pytest.raises(admission_mod.ReservationUnavailableError) as exc:
        controller.require_worker_headroom(_state_payload(**overrides))
    err = exc.value
    assert err.http_status == 503
    assert err.code == "insufficient_capacity"
    assert err.retry_after_s is not None and err.retry_after_s > 0
    assert err.as_response() == {
        "detail": err.public_message,
        "code": "insufficient_capacity",
        "retry_after_s": err.retry_after_s,
    }


# ---------------------------------------------------------------------------
# Submission: worker mode is enqueue-only (search path)
# ---------------------------------------------------------------------------


@pytest.fixture()
def clock():
    return clock_mod.FakeClock(start=1000.0)


def test_worker_mode_search_enqueues_without_dispatching(tmp_path, clock, monkeypatch):
    settings = FakeSettings()
    store, artifacts, _controller, _service = _build(tmp_path, clock, settings)
    controller = admission_mod.AdmissionController(
        store, artifacts, settings=settings, clock=clock.time
    )
    service = submission.SubmissionService(
        store, artifacts, controller, settings=settings, clock=clock.time
    )
    settings.execution_mode = "worker"
    pipeline = PipelineFake()
    download = DownloadFake(tmp_path / "dl" / "track.wav")
    monkeypatch.setattr(submission, "_validation", lambda: ValidationStub())
    monkeypatch.setattr(submission, "call_pipeline_process_audio", pipeline)
    monkeypatch.setattr(submission, "call_download_and_verify", download)
    try:
        assert service.execution_mode == "worker"
        assert service.enqueue_only is True

        async def main():
            ack = await service.submit_search(
                title="Song", artist="Artist", principal="alice"
            )
            await asyncio.sleep(0.05)  # a dispatcher would have claimed by now
            return await service.get_view(ack.id, "alice")

        view = run(main())
        assert view is not None
        assert view.job.status == "pending"
        assert view.job.work_id is not None
        work = store.get_work(view.job.work_id)
        assert work is not None and work.state == "queued"
        assert pipeline.call_count == 0
        assert download.call_count == 0
    finally:
        service.close()
        store.close()


def test_in_process_mode_is_not_enqueue_only(tmp_path, clock):
    settings = FakeSettings()
    store, artifacts, _controller, service = _build(tmp_path, clock, settings)
    try:
        assert service.execution_mode == "in_process"
        assert service.enqueue_only is False
    finally:
        service.close()
        store.close()


def test_worker_mode_queue_meta_maps_persisted_state_to_legacy_vocabulary(
    tmp_path, clock, monkeypatch
):
    settings = FakeSettings()
    store, artifacts, _controller, service = _build(tmp_path, clock, settings)
    settings.execution_mode = "worker"
    try:
        for persisted, expected in (
            ("ready", "idle"),
            ("busy", "busy"),
            ("waiting_for_models", "unknown"),
            ("offline", "unknown"),
        ):
            monkeypatch.setattr(
                config,
                "read_worker_state",
                lambda persisted=persisted: {"state": persisted},
            )
            assert service._worker_state() == expected
    finally:
        service.close()
        store.close()


# ---------------------------------------------------------------------------
# Routes/main: legacy contracts + worker-mode lightweight branches
# ---------------------------------------------------------------------------


def test_models_status_legacy_shape_preserved_in_process(monkeypatch):
    from ttml_fixer import routes
    from ttml_fixer.services import model_registry

    monkeypatch.delenv("TTML_FIXER_EXECUTION_MODE", raising=False)
    monkeypatch.setattr(
        model_registry,
        "status",
        lambda: [{"name": "asr", "title": "ASR", "status": "mock", "error": None}],
    )
    body = asyncio.run(routes.models_status())
    assert body == {
        "models": [{"name": "asr", "title": "ASR", "status": "mock", "error": None}]
    }


def test_models_status_worker_mode_reads_persisted_state(tmp_path, monkeypatch):
    from ttml_fixer import routes

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "worker-state.json").write_text(
        json.dumps(_state_payload(heartbeat_at=1000.0)), encoding="utf-8"
    )
    monkeypatch.setenv("TTML_FIXER_EXECUTION_MODE", "worker")
    monkeypatch.setenv("TTML_FIXER_STATE_DIR", str(state_dir))
    # The persisted-state reader is stubbed fresh; the route must not fall
    # back to the model registry in worker mode.
    monkeypatch.setattr(config, "read_worker_state", lambda *a, **k: _fresh_view())
    body: dict = asyncio.run(routes.models_status())  # type: ignore[assignment]
    assert body["execution_mode"] == "worker"
    assert body["models"] == []
    assert body["worker"]["state"] == "ready"


def _fresh_view():
    return {
        "schema_version": 1,
        "state": "ready",
        "heartbeat_at": 1000.0,
        "age_s": 0.0,
        "worker_id": "worker-a",
        "active_work_id": None,
        "memory_rss_bytes": 1234,
        "memory_safe": True,
        "disk_free_bytes": 10 * 1024**3,
        "disk_safe": True,
        "last_error_code": None,
    }


def test_health_worker_mode_is_lightweight_and_ok_when_worker_offline(
    tmp_path, monkeypatch
):
    from ttml_fixer import main

    monkeypatch.setenv("TTML_FIXER_EXECUTION_MODE", "worker")
    monkeypatch.setenv("TTML_FIXER_STATE_DIR", str(tmp_path / "empty-state"))
    body = asyncio.run(main.health())
    assert body["status"] == "ok"
    assert body["execution_mode"] == "worker"
    assert body["free_vram_mib"] is None
    assert body["worker"]["state"] == "offline"


def test_health_in_process_keeps_legacy_fields(monkeypatch):
    from ttml_fixer import main

    monkeypatch.delenv("TTML_FIXER_EXECUTION_MODE", raising=False)
    body = asyncio.run(main.health())
    assert body["status"] == "ok"
    assert body["execution_mode"] == "in_process"
    assert "free_vram_mib" in body
