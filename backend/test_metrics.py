"""Bounded aggregate telemetry contains no high-cardinality identities."""

from __future__ import annotations

import json

from ttml_fixer import metrics
from ttml_fixer.config import read_worker_state


def test_process_metrics_are_fixed_name_counters_and_stage_histograms():
    metrics.reset_for_tests()
    metrics.increment("cache_hits_total", 2)
    metrics.increment("owner-alice", 999)
    metrics.observe_stage("align", 2.0)
    metrics.observe_stage("unbounded-user-stage", 10.0)

    report = metrics.snapshot()
    assert report["counters"]["cache_hits_total"] == 2
    assert "owner-alice" not in report["counters"]
    histogram = report["histograms"]["stage_align_duration_seconds"]
    assert histogram["count"] == 1
    assert histogram["sum_seconds"] == 2.0
    assert histogram["buckets_le_seconds"]["5.0"] == 1
    assert "unbounded-user-stage" not in str(report)


def test_worker_stage_histograms_are_bounded_and_sanitized(tmp_path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    stage = {
        "count": 2,
        "sum_seconds": 3.5,
        "buckets_le_seconds": {"0.1": 0, "1.0": 1, "5.0": 2},
        "infinite": 2,
    }
    (state_dir / "worker-state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "state": "ready",
                "heartbeat_at": 100.0,
                "worker_id": "worker-private-id",
                "active_work_id": None,
                "memory_rss_bytes": 1024,
                "memory_safe": True,
                "disk_free_bytes": 4096,
                "disk_safe": True,
                "last_error_code": None,
                "child_restart_count": 3,
                "stage_durations": {
                    "stage_align_duration_seconds": stage,
                    "stage_owner_alice_duration_seconds": stage,
                },
            }
        ),
        encoding="utf-8",
    )

    state = read_worker_state(
        {"TTML_FIXER_STATE_DIR": str(state_dir)}, now=100.0
    )
    assert state["child_restart_count"] == 3
    assert state["stage_durations"] == {"stage_align_duration_seconds": stage}
    assert "worker_id" in state  # health state remains separately available
