#!/usr/bin/env python3
"""Tests for ttml_fixer.config: named profiles, aliases, validation, startup hooks.

Every test passes an explicit environment mapping (or ``monkeypatch``) so the
import-time/ambient environment can never leak between tests. Host allowance
is simulated through ``cpu_budget``/``memory_limit`` parameters and pure
parsers, never measured against the machine running the suite.
"""

from __future__ import annotations

import json

import pytest

from ttml_fixer import config
from ttml_fixer.config import ConfigError

GiB = 1024**3
MiB = 1024**2


@pytest.fixture(autouse=True)
def _reset_worker_state():
    config.reset_worker_state()
    yield
    config.reset_worker_state()


# ---------------------------------------------------------------------------
# Profile resolution and effective values
# ---------------------------------------------------------------------------


def test_default_profile_matches_existing_behavior():
    """Unset TTML_FIXER_PROFILE preserves today's GPU-era defaults exactly."""
    s = config.resolve_settings({}, cpu_budget=12)
    assert s.profile == config.PROFILE_DEFAULT
    assert s.execution_mode == "in_process"
    assert s.demucs_batch == 8
    assert s.ctc_batch == 8
    assert s.aligner_batch_segments == 8
    assert s.batch_item_count == 8
    assert s.transfer_workers == 4
    assert s.decode_workers == 4
    assert s.model_device == "auto"
    assert s.model_dtype == "fp16"
    assert s.torch_compile is True
    assert s.model_preload is True
    assert s.keep_models_loaded is True
    assert s.max_concurrent_jobs == 2
    assert s.clamps == ()


def test_homelab_cpu_profile_matches_roadmap_caps():
    """The named profile carries every §2 initial homelab choice."""
    s = config.resolve_settings(
        {"TTML_FIXER_PROFILE": "homelab-cpu"}, cpu_budget=12, memory_limit=None
    )
    assert s.profile == config.PROFILE_HOMELAB_CPU
    # CPU thread model
    assert s.torch_intraop_threads == 4
    assert s.torch_interop_threads == 1
    assert s.omp_threads == 4
    assert s.mkl_threads == 4
    assert s.openblas_threads == 1
    assert s.numexpr_threads == 1
    # device / dtype / compilation / preload
    assert s.model_device == "cpu"
    assert s.model_dtype == "fp32"
    assert s.torch_compile is False
    assert s.model_preload is False
    assert s.keep_models_loaded is True
    # batching and I/O workers
    assert s.batch_item_count == 1
    assert s.demucs_batch == 1
    assert s.ctc_batch == 1
    assert s.aligner_batch_segments == 1
    assert s.transfer_workers == 2
    assert s.decode_workers == 1
    assert s.api_processes == 1
    assert s.inference_workers == 1
    assert s.max_concurrent_jobs == 1
    # admission caps
    assert s.max_queued_work == 100
    assert s.max_active_per_principal == 3
    assert s.max_subscribers == 1000
    assert s.max_upload_bytes == 64 * MiB
    assert s.max_decoded_seconds == 900
    assert s.queue_wait_deadline_s == 86400
    assert s.processing_deadline_s == 7200
    # storage and memory caps
    assert s.spool_max_bytes == 8 * GiB
    assert s.result_cache_max_bytes == 2 * GiB
    assert s.disk_reserve_bytes == 5 * GiB
    assert s.worker_memory_max_bytes == 32 * GiB
    assert s.job_retention_s == 7 * 24 * 3600
    assert s.result_retention_s == 30 * 24 * 3600


def test_execution_mode_is_validated_and_legacy_default_is_in_process():
    assert config.resolve_settings({}, cpu_budget=12).execution_mode == "in_process"
    assert config.resolve_settings(
        {"TTML_FIXER_EXECUTION_MODE": "worker"}, cpu_budget=12
    ).execution_mode == "worker"
    with pytest.raises(ConfigError):
        config.resolve_settings(
            {"TTML_FIXER_EXECUTION_MODE": "background"}, cpu_budget=12
        )


def test_profile_aliases_and_rejects_unknown():
    assert config.resolve_profile({"TTML_FIXER_PROFILE": "homelab"}) == config.PROFILE_HOMELAB_CPU
    assert config.resolve_profile({"TTML_FIXER_PROFILE": "homelab_cpu"}) == config.PROFILE_HOMELAB_CPU
    assert config.resolve_profile({"TTML_FIXER_PROFILE": "legacy"}) == config.PROFILE_DEFAULT
    assert config.resolve_profile({}) == config.PROFILE_DEFAULT
    with pytest.raises(ConfigError):
        config.resolve_profile({"TTML_FIXER_PROFILE": "quantum"})


def test_existing_env_names_act_as_aliases():
    """Pre-existing TTML_FIXER_* names keep working through documented aliases."""
    s = config.resolve_settings(
        {
            "TTML_FIXER_DOWNLOAD_CONCURRENCY": "3",
            "TTML_FIXER_CPU_THREADS": "2",
            "TTML_FIXER_DEMUCS_BATCH": "5",
            "TTML_FIXER_MODEL_DEVICE": "cuda",
            "TTML_FIXER_DEMUCS_FP32": "true",
        },
        cpu_budget=12,
    )
    assert s.transfer_workers == 3
    assert s.sources["transfer_workers"] == "TTML_FIXER_DOWNLOAD_CONCURRENCY"
    assert s.torch_intraop_threads == 2
    assert s.demucs_batch == 5
    assert s.model_device == "cuda"
    assert s.model_dtype == "fp32"  # legacy boolean alias
    assert s.ctc_batch == 8  # untouched


def test_canonical_names_win_over_aliases():
    s = config.resolve_settings(
        {
            "TTML_FIXER_TRANSFER_WORKERS": "2",
            "TTML_FIXER_DOWNLOAD_CONCURRENCY": "9",
        },
        cpu_budget=12,
    )
    assert s.transfer_workers == 2
    assert s.sources["transfer_workers"] == "TTML_FIXER_TRANSFER_WORKERS"


def test_batch_item_count_shared_fallback():
    env = {"TTML_FIXER_BATCH_ITEM_COUNT": "3"}
    s = config.resolve_settings(env, cpu_budget=12)
    assert s.demucs_batch == 3
    assert s.ctc_batch == 3
    assert s.aligner_batch_segments == 3

    env["TTML_FIXER_CTC_BATCH"] = "2"
    s = config.resolve_settings(env, cpu_budget=12)
    assert s.demucs_batch == 3
    assert s.ctc_batch == 2
    assert s.aligner_batch_segments == 3


# ---------------------------------------------------------------------------
# Validation: deterministic reject for garbage, deterministic clamp for range
# ---------------------------------------------------------------------------


def test_unparseable_values_are_rejected():
    for env in (
        {"TTML_FIXER_MAX_UPLOAD_BYTES": "abc"},
        {"TTML_FIXER_TORCH_COMPILE": "maybe"},
        {"TTML_FIXER_MODEL_DEVICE": "tpu"},
        {"TTML_FIXER_MODEL_DTYPE": "int8"},
        {"TTML_FIXER_PROFILE": "quantum"},
        {"TTML_FIXER_MAX_QUEUED_WORK": "1.5"},
    ):
        with pytest.raises(ConfigError):
            config.resolve_settings(env, cpu_budget=12)


def test_out_of_range_values_clamp_deterministically():
    s = config.resolve_settings(
        {
            "TTML_FIXER_TRANSFER_WORKERS": "0",
            "TTML_FIXER_MAX_UPLOAD_BYTES": str(10 * GiB),
        },
        cpu_budget=12,
    )
    assert s.transfer_workers == 1
    assert s.max_upload_bytes == 1 * GiB
    assert len(s.clamps) == 2
    # Deterministic: identical input yields identical output and clamps.
    again = config.resolve_settings(
        {
            "TTML_FIXER_TRANSFER_WORKERS": "0",
            "TTML_FIXER_MAX_UPLOAD_BYTES": str(10 * GiB),
        },
        cpu_budget=12,
    )
    assert again.as_dict() == s.as_dict()
    assert again.clamps == s.clamps

    s2 = config.resolve_settings({"TTML_FIXER_TRANSFER_WORKERS": "999"}, cpu_budget=12)
    assert s2.transfer_workers == 16


def test_requested_differs_from_effective_after_clamping():
    s = config.resolve_settings({"TTML_FIXER_TRANSFER_WORKERS": "999"}, cpu_budget=12)
    assert s.requested["transfer_workers"] == 999
    assert s.values["transfer_workers"] == 16


# ---------------------------------------------------------------------------
# Simulated CPU / memory allowances
# ---------------------------------------------------------------------------


def test_cgroup_cpu_parsers():
    assert config.parse_cgroup_v2_cpu_max("max 100000") is None
    assert config.parse_cgroup_v2_cpu_max("400000 100000") == 4
    assert config.parse_cgroup_v2_cpu_max("300000 100000") == 3
    assert config.parse_cgroup_v2_cpu_max("garbage") is None
    assert config.parse_cgroup_v1_cpu_quota("-1", "100000") is None
    assert config.parse_cgroup_v1_cpu_quota("150000", "100000") == 1
    assert config.parse_cgroup_v1_cpu_quota("250000", "100000") == 2


def test_combine_cpu_signals_takes_tightest():
    assert config.combine_cpu_signals(None, 4, None, 12, 12) == 4
    assert config.combine_cpu_signals(2, 4, None, 12, 12) == 2
    assert config.combine_cpu_signals(None, None, 3, 12, 12) == 3
    assert config.combine_cpu_signals(None, None, None, 2, 12) == 2
    assert config.combine_cpu_signals(None, None, None, None, None) == 1


def test_detect_cpu_budget_override_and_cgroup_cap():
    assert config.detect_cpu_budget({"TTML_FIXER_CPU_BUDGET": "3"}) == 3
    with pytest.raises(ConfigError):
        config.detect_cpu_budget({"TTML_FIXER_CPU_BUDGET": "x"})

    def reader(path: str) -> str | None:
        return {" /sys/fs/cgroup/cpu.max".strip(): "400000 100000"}.get(path)

    # The cgroup quota can only ever tighten the budget, never loosen it.
    assert config.detect_cpu_budget({}, reader=reader) <= 4


def test_thread_settings_clamp_to_simulated_cpu_allowance():
    s = config.resolve_settings(
        {"TTML_FIXER_PROFILE": "homelab-cpu"}, cpu_budget=2, memory_limit=None
    )
    assert s.torch_intraop_threads == 2
    assert s.torch_interop_threads == 1
    assert s.omp_threads == 2
    assert s.mkl_threads == 2
    assert any("torch_intraop_threads" in note for note in s.clamps)


def test_worker_state_reader_reports_offline_for_missing_or_stale_file(tmp_path):
    env = {"TTML_FIXER_STATE_DIR": str(tmp_path)}
    missing = config.read_worker_state(env, now=1000.0)
    assert missing["state"] == "offline"
    assert missing["memory_safe"] is None

    path = config.worker_state_path(env)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "schema_version": 1,
        "state": "ready",
        "heartbeat_at": 1000.0,
        "worker_id": "worker-a",
        "active_work_id": None,
        "memory_rss_bytes": 1234,
        "memory_safe": True,
        "disk_free_bytes": 5678,
        "disk_safe": True,
        "last_error_code": None,
    }
    path.write_text(json.dumps(state), encoding="utf-8")
    fresh = config.read_worker_state(env, now=1010.0)
    assert fresh["state"] == "ready"
    assert fresh["memory_rss_bytes"] == 1234
    # Freshness is bounded by worker_lock_ttl_s (300s by default), per R4.
    assert config.read_worker_state(env, now=1040.0)["state"] == "ready"
    assert config.read_worker_state(env, now=1301.0)["state"] == "offline"

    state["last_error_code"] = "secret=value"
    path.write_text(json.dumps(state), encoding="utf-8")
    assert config.read_worker_state(env, now=1000.0)["state"] == "offline"


def test_memory_parsers_and_ceiling():
    assert config.parse_cgroup_memory_limit("max") is None
    assert config.parse_cgroup_memory_limit(str(2**62)) is None  # v1 "unlimited"
    assert config.parse_cgroup_memory_limit("8589934592") == 8 * GiB
    assert config.worker_memory_ceiling(32 * GiB, None) == 32 * GiB
    assert config.worker_memory_ceiling(32 * GiB, 48 * GiB) == 32 * GiB
    assert config.worker_memory_ceiling(32 * GiB, 16 * GiB) == 8 * GiB
    assert config.worker_memory_ceiling(32 * GiB, 8 * GiB) == 4 * GiB
    assert config.worker_memory_ceiling(32 * GiB, 2 * GiB) == 1 * GiB


def test_worker_memory_ceiling_reduced_by_detected_allowance():
    s = config.resolve_settings(
        {"TTML_FIXER_PROFILE": "homelab-cpu"}, cpu_budget=12, memory_limit=16 * GiB
    )
    assert s.worker_memory_max_bytes == 8 * GiB
    assert s.requested["worker_memory_max_bytes"] == 32 * GiB
    assert any("worker_memory_max_bytes" in note for note in s.clamps)


# ---------------------------------------------------------------------------
# Startup hook: thread-pool environment before native imports
# ---------------------------------------------------------------------------


def test_apply_startup_environment_exports_profile_values():
    env: dict[str, str] = {"TTML_FIXER_PROFILE": "homelab-cpu"}
    summary = config.apply_startup_environment(env)
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["NUMEXPR_NUM_THREADS"] == "1"
    # Legacy reader names see the profile values (activation bridge).
    assert env["TTML_FIXER_DEMUCS_BATCH"] == "1"
    assert env["TTML_FIXER_CTC_BATCH"] == "1"
    assert env["TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS"] == "1"
    assert env["TTML_FIXER_DOWNLOAD_CONCURRENCY"] == "2"
    assert env["TTML_FIXER_DECODE_WORKERS"] == "1"
    assert env["TTML_FIXER_MODEL_DEVICE"] == "cpu"
    assert env["TTML_FIXER_DEMUCS_FP32"] == "true"
    assert env["TTML_FIXER_TORCH_COMPILE"] == "false"
    assert env["TTML_FIXER_PRELOAD_MODELS"] == "false"
    assert env["TTML_FIXER_MAX_CONCURRENT_JOBS"] == "1"
    assert summary["profile"] == config.PROFILE_HOMELAB_CPU


def test_apply_startup_environment_default_profile_changes_nothing():
    env: dict[str, str] = {}
    summary = config.apply_startup_environment(env)
    assert env == {}
    assert summary["exported"] == {}


def test_apply_startup_environment_preserves_explicit_user_values():
    env: dict[str, str] = {
        "TTML_FIXER_PROFILE": "homelab-cpu",
        "OMP_NUM_THREADS": "7",
        "TTML_FIXER_DEMUCS_BATCH": "5",
    }
    config.apply_startup_environment(env)
    assert env["OMP_NUM_THREADS"] == "7"  # alias value untouched
    assert env["TTML_FIXER_DEMUCS_BATCH"] == "5"  # canonical value untouched
    assert env["MKL_NUM_THREADS"] == "4"  # profile default still exported


def test_apply_startup_environment_canonical_wins_over_alias():
    env: dict[str, str] = {"TTML_FIXER_OMP_THREADS": "7", "OMP_NUM_THREADS": "9"}
    config.apply_startup_environment(env)
    assert env["OMP_NUM_THREADS"] == "7"  # canonical request exported over alias


def test_apply_startup_environment_is_idempotent():
    env: dict[str, str] = {"TTML_FIXER_PROFILE": "homelab-cpu"}
    first = config.apply_startup_environment(env)
    snapshot = dict(env)
    second = config.apply_startup_environment(env)
    assert env == snapshot
    assert second["exported"] == {}
    assert first["exported"] == {
        key: snapshot[key] for key in first["exported"]
    }, "exported values must match the resulting environment"


# ---------------------------------------------------------------------------
# Worker startup hook: torch intra/inter-op limits, once per process
# ---------------------------------------------------------------------------


class _FakeTorch:
    def __init__(self) -> None:
        self.intra: list[int] = []
        self.inter: list[int] = []

    def set_num_threads(self, n: int) -> None:
        self.intra.append(n)

    def set_num_interop_threads(self, n: int) -> None:
        self.inter.append(n)


def test_worker_startup_sets_torch_threads_exactly_once():
    fake = _FakeTorch()
    env: dict[str, str] = {"TTML_FIXER_PROFILE": "homelab-cpu"}
    result = config.worker_startup(fake, env)
    assert fake.intra == [4]
    assert fake.inter == [1]
    assert result["worker_state"]["torch_threads_initialized"] is True

    # Never per job: repeated calls must not touch process-global torch state.
    config.worker_startup(fake, env)
    config.worker_startup(fake, env)
    assert fake.intra == [4]
    assert fake.inter == [1]

    state = config.initialized_worker_state()
    assert state["torch_intraop_threads"] == 4
    assert state["torch_interop_threads"] == 1


def test_worker_startup_respects_simulated_cpu_allowance():
    fake = _FakeTorch()
    env: dict[str, str] = {
        "TTML_FIXER_PROFILE": "homelab-cpu",
        "TTML_FIXER_CPU_BUDGET": "2",
    }
    config.worker_startup(fake, env)
    assert fake.intra == [2]
    assert fake.inter == [1]


def test_worker_startup_default_profile_leaves_torch_untouched():
    fake = _FakeTorch()
    result = config.worker_startup(fake, {})
    assert fake.intra == []
    assert fake.inter == []
    assert result["worker_state"]["torch_threads_initialized"] is False


def test_env_aliases_stay_in_sync_with_constants():
    """Config aliases must keep matching the existing constants env names."""
    from ttml_fixer import constants

    assert constants.ENV_DOWNLOAD_CONCURRENCY == "TTML_FIXER_DOWNLOAD_CONCURRENCY"
    assert constants.ENV_DEMUCS_BATCH == "TTML_FIXER_DEMUCS_BATCH"
    assert constants.ENV_CTC_BATCH == "TTML_FIXER_CTC_BATCH"
    assert constants.ENV_ALIGN_BATCH_MAX_SEGMENTS == "TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS"
    assert constants.ENV_MODEL_DEVICE == "TTML_FIXER_MODEL_DEVICE"
    assert constants.ENV_TORCH_COMPILE == "TTML_FIXER_TORCH_COMPILE"
    assert constants.ENV_PRELOAD_MODELS == "TTML_FIXER_PRELOAD_MODELS"
    assert constants.ENV_MAX_CONCURRENT_JOBS == "TTML_FIXER_MAX_CONCURRENT_JOBS"

    names = {spec.env for spec in config.SETTING_SPECS}
    aliases = {a for spec in config.SETTING_SPECS for a in spec.aliases}
    # TTML_FIXER_DECODE_WORKERS is owned by services/audio.py (same name).
    assert "TTML_FIXER_DECODE_WORKERS" in names | aliases
    for legacy in (
        constants.ENV_DOWNLOAD_CONCURRENCY,
        constants.ENV_DEMUCS_BATCH,
        constants.ENV_CTC_BATCH,
        constants.ENV_ALIGN_BATCH_MAX_SEGMENTS,
        constants.ENV_MODEL_DEVICE,
        constants.ENV_TORCH_COMPILE,
        constants.ENV_PRELOAD_MODELS,
        constants.ENV_MAX_CONCURRENT_JOBS,
    ):
        assert legacy in names | aliases
