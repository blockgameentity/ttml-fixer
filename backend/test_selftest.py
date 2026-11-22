"""R9 service scenario acceptance, using only temporary synthetic state."""

from __future__ import annotations

import pytest

from ttml_fixer.selftest import run_scenario


def test_selftest_requires_at_least_one_thousand_requests():
    with pytest.raises(ValueError, match="at least 1000"):
        run_scenario("cpu-shared-service", 999)


def test_cpu_shared_service_scenario_accounts_for_load_and_recovery():
    report = run_scenario("cpu-shared-service", 1000)
    assert report["passed"] is True
    assert report["synthetic_only"] is True
    assert report["requests"] >= 1000
    assert report["accepted"] + report["rejected_overload"] == report["requests"]
    assert report["accepted"] == report["terminal_jobs"]
    assert report["singleflight_joins"] > 0
    assert report["peak_queued_work"] <= report["queue_limit"]
    assert report["peak_active_subscribers"] <= report["subscriber_limit"]
    assert report["worker_recovered_work_items"] >= 1
    assert report["api_restarts"] == 1
    assert report["fair_principals_in_first_three_claims"] == 3
    assert report["real_media_or_models_used"] is False
    assert report["throughput_claimed"] is False
