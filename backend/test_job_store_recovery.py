"""Startup reconciliation and pruning for the durable job store (R2.3/R2.4).

DB-side recovery semantics against temporary SQLite databases with a
deterministic fake clock:

* stale active leases reclaimed with bounded attempts (requeue then terminal);
* interrupted publications resolved (finalised when durable, else requeued);
* a missing input artifact becomes an explicit terminal error, never a stuck
  job;
* queued jobs stay discoverable; queue-wait and processing deadlines produce
  explicit terminal outcomes;
* expiry/count/byte pruning with reference checks — never deletes active or
  referenced rows; unreferenced artifacts become sweepable in two phases.

All offline; the real store source loads through ``test_support.loader``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from test_support import clock as clock_mod
from test_support import loader

# Every test in this module must run offline.
pytestmark = pytest.mark.usefixtures("offline_guard")


def _load():
    return loader.load_service("job_store")


def _store(tmp_path: Path, fake_clock, **overrides):
    js = _load()
    limits = {
        "lease_ttl_s": 60,
        "max_attempts": 2,
        "worker_lock_ttl_s": 120,
        "queue_wait_deadline_s": 300,
        "processing_deadline_s": 900,
        "job_retention_s": 3600,
        "result_retention_s": 7200,
        "cache_count_cap": 100,
        "cache_byte_cap": 10**9,
        "sweep_grace_s": 60,
    }
    limits.update(overrides)
    handle = js.JobStore(str(tmp_path / "jobs.sqlite3"), clock=fake_clock.time, **limits)
    return js, handle


@pytest.fixture()
def clock():
    return clock_mod.FakeClock(start=1000.0)


@pytest.fixture()
def store(tmp_path: Path, clock):
    js, handle = _store(tmp_path, clock)
    yield js, handle
    handle.close()


def _fake_artifact(js, ref_id: str, obj_path: str):
    return js.ArtifactRef(ref_id, obj_path, "f" * 64, 256)


def _admit_and_claim(
    js,
    handle,
    worker: str = "w1",
    work_key: str = "wk",
    lock_ttl_s: float = 300,
    lease_ttl_s: float = 60,
    **kwargs,
):
    handle.acquire_worker_lock(worker, ttl_s=lock_ttl_s)
    admission = handle.admit_job(owner="alice", work_key=work_key, **kwargs)
    claim = handle.claim_next(worker=worker, lease_ttl_s=lease_ttl_s)
    assert claim is not None
    return admission, claim


# ---------------------------------------------------------------------------
# Stale lease reclamation
# ---------------------------------------------------------------------------


def test_reconcile_requeues_stale_lease_within_attempts(store, clock):
    js, handle = store
    admission, claim = _admit_and_claim(js, handle, lock_ttl_s=30, lease_ttl_s=30)
    clock.advance(10)
    assert handle.reconcile().requeued == ()  # lease still live
    clock.advance(60)  # lease (30s) and crashed worker's lock expired
    report = handle.reconcile()
    assert report.requeued == (claim.work_id,)
    work = handle.get_work(claim.work_id)
    assert work.state == "queued"
    assert work.lease_owner is None
    # The reclaimed item is claimable again (bounded attempts).
    handle.acquire_worker_lock("w2", ttl_s=300)
    again = handle.claim_next(worker="w2")
    assert again is not None
    assert again.work_id == claim.work_id
    assert again.work.attempts == 2


def test_reconcile_reclaim_is_bounded_by_attempts(store, clock):
    js, handle = store
    admission, claim = _admit_and_claim(js, handle)
    clock.advance(120)
    assert handle.reconcile().requeued == (claim.work_id,)
    handle.acquire_worker_lock("w1", ttl_s=300)
    second = handle.claim_next(worker="w1")
    assert second is not None
    clock.advance(120)  # second and final attempt lost its lease too
    report = handle.reconcile()
    assert report.failed_attempts_exhausted == (claim.work_id,)
    work = handle.get_work(claim.work_id)
    assert work.state == "failed"
    assert work.terminal_reason == "attempts_exhausted"
    job = handle.get_job(admission.job_id, "alice")
    assert job.status == "failed"
    assert job.terminal_reason == "attempts_exhausted"


def test_reconcile_reclaims_when_lease_owner_lost_worker_lock(store, clock):
    """A live lease held by a worker without the lock is reclaimable."""
    js, handle = store
    admission, claim = _admit_and_claim(js, handle, worker="w1")
    assert handle.release_worker_lock("w1") is True  # worker gone, lease unexpired
    report = handle.reconcile()
    assert report.requeued == (claim.work_id,)


def test_reconcile_never_touches_live_leases(store, clock):
    js, handle = store
    admission, claim = _admit_and_claim(js, handle, worker="w1")
    handle.heartbeat_worker_lock("w1", ttl_s=300)
    for _ in range(3):
        clock.advance(20)
        assert handle.heartbeat(claim.work_id, "w1", claim.fencing_generation)
        report = handle.reconcile()
        assert report.total == 0
    work = handle.get_work(claim.work_id)
    assert work.state == "claimed"


# ---------------------------------------------------------------------------
# Interrupted publications
# ---------------------------------------------------------------------------


def test_interrupted_publication_finalises_when_result_is_durable(store, clock):
    """Crash after registering the result but before completion resolves."""
    js, handle = store
    admission, claim = _admit_and_claim(js, handle, lock_ttl_s=30, lease_ttl_s=30)
    result = _fake_artifact(js, "art-res", "objects/re/sult")
    handle.register_artifact(result)
    handle.begin_publish(claim.work_id, claim.fencing_generation, result_artifact=result)
    # Crash: no complete_work call.  The lease eventually expires.
    clock.advance(120)
    report = handle.reconcile()
    assert report.finalized_publications == (claim.work_id,)
    work = handle.get_work(claim.work_id)
    assert work.state == "done"
    assert work.result_artifact_id == result.id
    job = handle.get_job(admission.job_id, "alice")
    assert job.status == "completed"
    assert job.terminal_reason == "completed"
    # Completed output is published for sweep protection.
    assert handle.mark_result_published(result.id) is True  # idempotent
    counts = handle.counts()
    assert counts["artifacts"].get("published") == 1


def test_interrupted_publication_without_result_requeues(store, clock):
    js, handle = store
    admission, claim = _admit_and_claim(js, handle)
    handle.begin_publish(claim.work_id, claim.fencing_generation)
    clock.advance(120)
    report = handle.reconcile()
    assert report.failed_publications == ()
    assert report.requeued == (claim.work_id,)
    work = handle.get_work(claim.work_id)
    assert work.state == "queued"


def test_interrupted_publication_with_unverifiable_result_is_not_trusted(store, clock):
    js, handle = store
    admission, claim = _admit_and_claim(js, handle, lock_ttl_s=30, lease_ttl_s=30)
    result = _fake_artifact(js, "art-corrupt", "objects/co/rrupt")
    handle.register_artifact(result)
    handle.begin_publish(claim.work_id, claim.fencing_generation, result_artifact=result)
    clock.advance(120)
    # The artifact file fails verification: never published as trusted.
    report = handle.reconcile(verify_artifact=lambda ref: False)
    assert report.failed_publications == (claim.work_id,)
    assert report.finalized_publications == ()
    assert report.requeued == (claim.work_id,)
    work = handle.get_work(claim.work_id)
    assert work.state == "queued"


# ---------------------------------------------------------------------------
# Missing inputs are explicit terminal errors
# ---------------------------------------------------------------------------


def test_missing_input_artifact_becomes_terminal_error(store, clock):
    js, handle = store
    ref = _fake_artifact(js, "art-in", "objects/in/put")
    handle.register_artifact(ref)
    admission = handle.admit_job(
        owner="alice", work_key="wk", input_ref=(ref.id, ref.path_token, ref.sha256, ref.size)
    )
    # The file disappears (disk failure / sweep mistake): explicit terminal.
    report = handle.reconcile(verify_artifact=lambda artifact: False)
    assert report.input_missing == (admission.work_id,)
    work = handle.get_work(admission.work_id)
    assert work.state == "failed"
    assert work.terminal_reason == "input_missing"
    job = handle.get_job(admission.job_id, "alice")
    assert job.status == "failed"
    assert job.internal_state == "failed"
    assert job.terminal_reason == "input_missing"
    # Never stuck: the work item is not claimable.
    handle.acquire_worker_lock("w1", ttl_s=300)
    assert handle.claim_next(worker="w1") is None


def test_reconcile_is_dry_run_safe(store, clock):
    js, handle = store
    admission, claim = _admit_and_claim(js, handle)
    clock.advance(120)
    report = handle.reconcile(dry_run=True)
    assert report.requeued == (claim.work_id,)
    work = handle.get_work(claim.work_id)
    assert work.state == "claimed"  # rolled back
    real = handle.reconcile()
    assert real.requeued == (claim.work_id,)


# ---------------------------------------------------------------------------
# Deadlines
# ---------------------------------------------------------------------------


def test_queue_wait_deadline_expiry_is_explicit(store, clock):
    js, handle = store
    admission = handle.admit_job(owner="alice", work_key="slow")
    clock.advance(400)  # queue wait deadline is 300s
    report = handle.reconcile()
    assert report.expired_jobs == (admission.job_id,)
    assert report.expired_work == (admission.work_id,)
    job = handle.get_job(admission.job_id, "alice")
    assert job.status == "failed"
    assert job.internal_state == "expired"
    assert job.terminal_reason == "queue_wait_deadline_exceeded"


def test_processing_deadline_expiry_is_explicit(store, clock):
    js, handle = store
    admission, claim = _admit_and_claim(js, handle)
    clock.advance(950)  # processing deadline is 900s from claim
    report = handle.reconcile()
    assert report.failed_processing_deadline == (claim.work_id,)
    work = handle.get_work(claim.work_id)
    assert work.state == "failed"
    assert work.terminal_reason == "processing_deadline_exceeded"
    job = handle.get_job(admission.job_id, "alice")
    assert job.internal_state == "expired"
    assert job.terminal_reason == "processing_deadline_exceeded"


def test_joining_running_work_inherits_processing_deadline(store, clock):
    js, handle = store
    admission, claim = _admit_and_claim(js, handle)
    joiner = handle.admit_job(owner="alice", work_key="wk")
    joined = handle.get_job(joiner.job_id, "alice")
    assert joined.started_at == claim.work.started_at
    assert joined.expires_at is not None


# ---------------------------------------------------------------------------
# Pruning: reference checks first
# ---------------------------------------------------------------------------


def test_prune_never_deletes_referenced_or_active_rows(store, clock):
    js, handle = store
    ref = _fake_artifact(js, "art-keep", "objects/ke/ep")
    handle.register_artifact(ref)
    admission = handle.admit_job(
        owner="alice", work_key="live", input_ref=(ref.id, ref.path_token, ref.sha256, ref.size)
    )
    handle.put_cache_entry(
        scope="owner:alice",
        output_key="cached",
        schema_fingerprint="s",
        config_fingerprint="c",
        model_fingerprint="m",
        source_identity="{}",
        checksum="1" * 64,
        size_bytes=10,
        artifact_id=ref.id,
        ttl_s=10_000,
    )
    # Aggressive pruning cannot touch active jobs, live work, or the
    # referenced artifact (even with zero grace and zero TTLs).
    clock.advance(100)
    report = handle.prune(job_ttl_s=0, result_ttl_s=100_000, sweep_grace_s=0)
    assert ref.id not in [r.id for r in report.sweepable_artifacts]
    assert ref.id not in report.deleted_artifacts
    assert admission.job_id not in report.deleted_jobs
    assert handle.get_job(admission.job_id, "alice") is not None
    assert handle.is_referenced(ref.id) is True
    assert handle.get_cache_entry(scope="owner:alice", output_key="cached") is not None


def test_prune_unreferenced_artifact_is_two_phase(store, clock):
    js, handle = store
    orphan = _fake_artifact(js, "art-orphan", "objects/or/phan")
    handle.register_artifact(orphan)
    # Not yet past the grace period: untouched.
    assert handle.prune(sweep_grace_s=60).sweepable_artifacts == ()
    clock.advance(61)
    first = handle.prune(sweep_grace_s=60)
    assert [r.id for r in first.sweepable_artifacts] == [orphan.id]
    assert first.deleted_artifacts == ()  # marked, row kept for the file sweep
    assert [ref.id for ref in handle.iter_artifact_refs()] == [orphan.id]
    # Second prune (after the file sweep) deletes the row.
    second = handle.prune(sweep_grace_s=60)
    assert second.deleted_artifacts == (orphan.id,)
    assert list(handle.iter_artifact_refs()) == []


def test_prune_sweepable_row_revived_by_new_reference_survives(store, clock):
    js, handle = store
    orphan = _fake_artifact(js, "art-revive", "objects/re/vive")
    handle.register_artifact(orphan)
    clock.advance(61)
    handle.prune(sweep_grace_s=60)  # marks sweepable
    # A new request references the artifact before the file sweep runs.
    handle.admit_job(
        owner="alice",
        work_key="needs-it",
        input_ref=(orphan.id, orphan.path_token, orphan.sha256, orphan.size),
    )
    second = handle.prune(sweep_grace_s=0)
    assert second.deleted_artifacts == ()
    assert handle.is_referenced(orphan.id) is True


def test_prune_cache_caps_evict_lru_first(store, clock):
    js, handle = store
    for index in range(5):
        handle.put_cache_entry(
            scope="owner:alice",
            output_key=f"key-{index}",
            schema_fingerprint="s",
            config_fingerprint="c",
            model_fingerprint="m",
            source_identity="{}",
            checksum=str(index) * 2,
            size_bytes=100,
            ttl_s=10_000,
        )
        clock.advance(1)  # distinct access times
    report = handle.prune(cache_count_cap=3, result_ttl_s=100_000)
    assert len(report.deleted_cache_entries) == 2
    # The two LRU entries went first.
    assert handle.get_cache_entry(scope="owner:alice", output_key="key-0") is None
    assert handle.get_cache_entry(scope="owner:alice", output_key="key-1") is None
    assert handle.get_cache_entry(scope="owner:alice", output_key="key-4") is not None


def test_prune_cache_byte_cap_evicts_until_under_budget(store, clock):
    js, handle = store
    for index in range(4):
        handle.put_cache_entry(
            scope="owner:alice",
            output_key=f"big-{index}",
            schema_fingerprint="s",
            config_fingerprint="c",
            model_fingerprint="m",
            source_identity="{}",
            checksum="ab",
            size_bytes=500,
            ttl_s=10_000,
        )
        clock.advance(1)
    report = handle.prune(cache_byte_cap=1000, cache_count_cap=100, result_ttl_s=100_000)
    assert len(report.deleted_cache_entries) == 2  # 4*500 -> <= 1000


def test_prune_ttl_is_an_upper_bound(store, clock):
    js, handle = store
    handle.put_cache_entry(
        scope="owner:alice",
        output_key="aged",
        schema_fingerprint="s",
        config_fingerprint="c",
        model_fingerprint="m",
        source_identity="{}",
        checksum="cd",
        size_bytes=10,
        ttl_s=100_000,  # expires_at far away
    )
    clock.advance(50)
    # The age cap removes it even though its explicit expiry is in the future.
    report = handle.prune(result_ttl_s=10)
    assert report.deleted_cache_entries
    assert handle.get_cache_entry(scope="owner:alice", output_key="aged") is None


def test_prune_deletes_only_terminal_job_and_work_metadata(store, clock):
    js, handle = store
    admission = handle.admit_job(owner="alice", work_key="done-key")
    handle.acquire_worker_lock("w1", ttl_s=300)
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    handle.complete_work(claim.work_id, claim.fencing_generation, result_ref="r")
    clock.advance(3601)  # past job retention 3600
    report = handle.prune()
    assert report.deleted_jobs == (admission.job_id,)
    assert report.deleted_work_items == (admission.work_id,)
    assert handle.get_job(admission.job_id, "alice") is None
    assert handle.get_work(admission.work_id) is None


def test_prune_dry_run_reports_without_committing(store, clock):
    js, handle = store
    orphan = _fake_artifact(js, "art-dry", "objects/dr/yrun")
    handle.register_artifact(orphan)
    clock.advance(61)
    report = handle.prune(sweep_grace_s=60, dry_run=True)
    assert [r.id for r in report.sweepable_artifacts] == [orphan.id]
    # Rolled back: still registered, not sweepable.
    counts = handle.counts()
    assert counts["artifacts"] == {"registered": 1}
