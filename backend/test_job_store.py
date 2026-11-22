"""Durable job-store semantics (roadmap R2.1/R2.3, §4.1) — offline tests.

Covers the transactional core of ``services/job_store.py`` against temporary
SQLite databases with a deterministic fake clock:

* versioned migrations (idempotent; fresh vs upgraded schema parity);
* durable admission with input-artifact atomicity and live-work dedup;
* owner-checked reads (one request never sees another user's requests);
* transactional claims, lease heartbeat, and bounded retry (2 attempts);
* fencing generations: a stale attempt can never publish after takeover;
* single-host worker ownership lock (a second worker cannot claim);
* public status strings + additive ``terminal_reason``;
* concurrency races (threads/connections claiming the same work item);
* safe errors (no secrets stored or logged).

Everything runs with the offline guard armed and loads the real store source
through ``test_support.loader`` (fresh module, no model stack, no network).
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from test_support import clock as clock_mod
from test_support import loader
from test_support.guard import guard_offline

# Every test in this module must run offline: the guard fails the test on
# network access, model-stack imports, or weight loading.
pytestmark = pytest.mark.usefixtures("offline_guard")

PUBLIC_STATUSES = (
    "pending",
    "downloading",
    "transcribing",
    "aligning",
    "formatting",
    "completed",
    "failed",
)


def _load():
    """Fresh standalone load of the real job-store source (stdlib-only)."""
    return loader.load_service("job_store")


def _load_db():
    return loader.load_service("db")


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
    store = js.JobStore(str(tmp_path / "jobs.sqlite3"), clock=fake_clock.time, **limits)
    return js, store


def _fake_artifact(js, ref_id: str = "art-1", obj_path: str = "objects/ab/cd"):
    return js.ArtifactRef(ref_id, obj_path, "a" * 64, 128)


@pytest.fixture()
def clock():
    return clock_mod.FakeClock(start=1000.0)


@pytest.fixture()
def store(tmp_path: Path, clock):
    js, handle = _store(tmp_path, clock)
    yield js, handle
    handle.close()


def _admit(js, handle, owner: str = "alice", work_key: str = "wk-1", **kwargs):
    return handle.admit_job(owner=owner, work_key=work_key, **kwargs)


# ---------------------------------------------------------------------------
# Loading and migrations
# ---------------------------------------------------------------------------


def test_job_store_source_loads_under_offline_guard():
    """The real source imports with the model-stack import blocker armed."""
    with guard_offline():
        module = loader.load_service("job_store")
    assert hasattr(module, "JobStore")
    assert hasattr(module, "Admission")


def test_fresh_database_is_at_current_schema_version(tmp_path: Path):
    db = _load_db()
    conn = db.connect(tmp_path / "fresh.sqlite3")
    try:
        version = db.migrate(conn)
        assert version == db.SCHEMA_VERSION
    finally:
        conn.close()


def test_migrations_are_idempotent_when_run_twice(tmp_path: Path):
    db = _load_db()
    conn = db.connect(tmp_path / "db.sqlite3")
    try:
        first = db.migrate(conn)
        snapshot_before = db.schema_snapshot(conn)
        second = db.migrate(conn)
        snapshot_after = db.schema_snapshot(conn)
        assert first == second == db.SCHEMA_VERSION
        assert snapshot_before == snapshot_after
    finally:
        conn.close()


def test_upgraded_database_matches_fresh_schema(tmp_path: Path):
    """A pre-version (v0) database upgrades to the exact fresh schema."""
    db = _load_db()
    fresh = db.connect(tmp_path / "fresh.sqlite3")
    upgraded = db.connect(tmp_path / "upgraded.sqlite3")
    try:
        db.migrate(fresh)
        # Simulate an older database: schema_meta exists at version 0 only.
        upgraded.execute(
            "CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        upgraded.execute(
            "INSERT INTO schema_meta (key, value) VALUES ('schema_version', '0')"
        )
        upgraded.commit()
        assert db.migrate(upgraded) == db.SCHEMA_VERSION
        assert db.schema_snapshot(upgraded) == db.schema_snapshot(fresh)
    finally:
        fresh.close()
        upgraded.close()


def test_concurrent_migrations_race_safely(tmp_path: Path):
    """Two service startups racing migrations cannot double-apply a step."""
    db = _load_db()
    path = tmp_path / "race.sqlite3"
    versions: list[int] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def _run() -> None:
        try:
            conn = db.connect(path)
            try:
                barrier.wait(timeout=10)
                versions.append(db.migrate(conn))
            finally:
                conn.close()
        except BaseException as exc:  # noqa: BLE001 - recorded for assertion
            errors.append(exc)

    threads = [threading.Thread(target=_run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert not errors, f"migration race raised: {errors}"
    assert versions == [db.SCHEMA_VERSION] * 4


# ---------------------------------------------------------------------------
# Admission: durability, dedup, input artifacts
# ---------------------------------------------------------------------------


def test_admission_is_durable_and_acknowledged(store, clock):
    js, handle = store
    admission = _admit(js, handle)
    job = handle.get_job(admission.job_id, "alice")
    assert job is not None
    assert job.status == "pending"
    assert job.internal_state == "admitted"
    assert job.work_id == admission.work_id
    assert admission.work_created is True
    work = handle.get_work(admission.work_id)
    assert work is not None
    assert work.state == "queued"
    assert work.scope == "owner:alice"
    assert work.attempts == 0


def test_duplicate_requests_share_one_live_work_item(store):
    js, handle = store
    first = _admit(js, handle, work_key="same-key")
    second = _admit(js, handle, owner="alice", work_key="same-key")
    assert first.work_created is True
    assert second.work_created is False
    assert first.work_id == second.work_id
    assert first.job_id != second.job_id
    # Different scope (another principal) must not share private work.
    third = _admit(js, handle, owner="bob", work_key="same-key")
    assert third.work_created is True
    assert third.work_id != first.work_id


def test_new_work_after_terminal_reuses_key(store, clock):
    js, handle = store
    first = _admit(js, handle, work_key="k")
    lock = handle.acquire_worker_lock("w1")
    assert lock is not None
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    handle.complete_work(claim.work_id, claim.fencing_generation, result_ref="r1")
    again = _admit(js, handle, work_key="k")
    assert again.work_created is True
    assert again.work_id != first.work_id


def test_admission_requires_registered_input_artifact(store):
    js, handle = store
    with pytest.raises(js.InputArtifactMissing):
        _admit(
            js,
            handle,
            input_ref=(  # plain tuple form
                "art-missing",
                "objects/aa/bb",
                "b" * 64,
                64,
            ),
        )
    # No dangling request was created.
    assert handle.list_jobs("alice") == ()


def test_admission_with_input_artifact_is_atomic_and_linked(store):
    js, handle = store
    ref = _fake_artifact(js)
    handle.register_artifact(ref)
    admission = _admit(js, handle, input_ref=(ref.id, ref.path_token, ref.sha256, ref.size))
    job = handle.get_job(admission.job_id, "alice")
    assert job is not None
    assert job.input_artifact_id == ref.id
    assert handle.is_referenced(ref.id) is True


def test_attach_input_artifact_fencing_check(store):
    js, handle = store
    ref = _fake_artifact(js, "art-in", "objects/in/put")
    handle.register_artifact(ref)
    admission = _admit(js, handle)
    assert handle.attach_input_artifact(admission.work_id, ref, fencing_generation=0) is True
    work = handle.get_work(admission.work_id)
    assert work is not None
    assert work.input_artifact_id == ref.id
    with pytest.raises(js.StaleFencingError):
        handle.attach_input_artifact(admission.work_id, ref, fencing_generation=99)


# ---------------------------------------------------------------------------
# Owner isolation
# ---------------------------------------------------------------------------


def test_owner_isolation_on_every_read(store):
    js, handle = store
    admission = _admit(js, handle, owner="alice")
    assert handle.get_job(admission.job_id, "alice") is not None
    assert handle.get_job(admission.job_id, "bob") is None  # no existence oracle
    assert handle.list_jobs("bob") == ()
    assert [job.id for job in handle.list_jobs("alice")] == [admission.job_id]
    # An admin-style read exists but is a separate, explicit method.
    assert handle.get_job_any(admission.job_id) is not None


def test_owner_isolation_on_cancellation(store):
    js, handle = store
    admission = _admit(js, handle, owner="alice")
    assert handle.cancel_job(admission.job_id, "bob") is False
    job = handle.get_job(admission.job_id, "alice")
    assert job is not None
    assert job.internal_state == "admitted"


# ---------------------------------------------------------------------------
# Worker lock
# ---------------------------------------------------------------------------


def test_second_worker_cannot_acquire_or_claim(store, clock):
    js, handle = store
    _admit(js, handle)
    assert handle.acquire_worker_lock("w1") is not None
    assert handle.acquire_worker_lock("w2") is None  # rejected
    with pytest.raises(js.WorkerLockError):
        handle.claim_next(worker="w2")
    # w1 can claim.
    assert handle.claim_next(worker="w1") is not None


def test_worker_lock_requires_holding_the_lock(store):
    js, handle = store
    _admit(js, handle)
    with pytest.raises(js.WorkerLockError):
        handle.claim_next(worker="nobody")
    lock = handle.acquire_worker_lock("w1")
    assert lock is not None
    assert lock.owner == "w1"
    assert handle.heartbeat_worker_lock("w2") is False
    assert handle.heartbeat_worker_lock("w1") is True
    assert handle.release_worker_lock("w2") is False
    assert handle.release_worker_lock("w1") is True
    # After release, another worker may take over.
    assert handle.acquire_worker_lock("w2") is not None


def test_expired_worker_lock_can_be_taken_over_with_new_generation(store, clock):
    js, handle = store
    first = handle.acquire_worker_lock("w1", ttl_s=30)
    assert first is not None
    clock.advance(60)
    second = handle.acquire_worker_lock("w2", ttl_s=30)
    assert second is not None
    assert second.owner == "w2"
    assert second.fencing_generation > first.fencing_generation


# ---------------------------------------------------------------------------
# Claims, leases, fencing, bounded retry
# ---------------------------------------------------------------------------


def test_claim_is_transactional_and_bumps_fencing(store, clock):
    js, handle = store
    _admit(js, handle)
    handle.acquire_worker_lock("w1")
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    assert claim.work.attempts == 1
    assert claim.work.lease_owner == "w1"
    assert claim.fencing_generation == 1
    # In-flight work is not claimable again.
    assert handle.claim_next(worker="w1") is None


def test_lease_heartbeat_renews_only_for_owner(store, clock):
    js, handle = store
    _admit(js, handle)
    handle.acquire_worker_lock("w1")
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    clock.advance(50)  # lease ttl 60: alive but close
    assert handle.heartbeat(claim.work_id, "w1", claim.fencing_generation) is True
    clock.advance(50)  # past the original 60s, within the renewal
    report = handle.reconcile()
    assert report.requeued == ()
    # A stale generation cannot renew.
    assert handle.heartbeat(claim.work_id, "w1", claim.fencing_generation + 5) is False


def test_stale_attempt_publication_is_rejected_after_takeover(store, clock):
    js, handle = store
    _admit(js, handle)
    handle.acquire_worker_lock("w1", ttl_s=30)
    first = handle.claim_next(worker="w1", lease_ttl_s=30)
    assert first is not None
    clock.advance(60)  # first lease and worker lock expire (crashed worker)
    report = handle.reconcile()
    assert report.requeued == (first.work_id,)
    handle.acquire_worker_lock("w2", ttl_s=300)
    second = handle.claim_next(worker="w2")
    assert second is not None
    assert second.fencing_generation > first.fencing_generation
    # The stale first attempt cannot publish or renew anything.
    with pytest.raises(js.StaleFencingError):
        handle.complete_work(first.work_id, first.fencing_generation, result_ref="stale")
    with pytest.raises(js.StaleFencingError):
        handle.set_phase(first.work_id, first.fencing_generation, "downloading")
    with pytest.raises(js.StaleFencingError):
        handle.fail_work(first.work_id, first.fencing_generation, error="late")
    assert handle.heartbeat(first.work_id, "w1", first.fencing_generation) is False
    # The replacement attempt completes normally.
    assert handle.complete_work(second.work_id, second.fencing_generation) is True


def test_bounded_retry_two_execution_attempts(store, clock):
    js, handle = store
    _admit(js, handle)
    handle.acquire_worker_lock("w1", ttl_s=300)

    first = handle.claim_next(worker="w1")
    assert first is not None
    assert first.work.attempts == 1
    assert handle.fail_work(first.work_id, first.fencing_generation, error="boom", retryable=True) == "queued"

    second = handle.claim_next(worker="w1")
    assert second is not None
    assert second.work_id == first.work_id
    assert second.work.attempts == 2
    assert handle.fail_work(second.work_id, second.fencing_generation, error="boom again", retryable=True) == "failed"

    # Bounded: no third execution attempt, explicit terminal reason.
    assert handle.claim_next(worker="w1") is None
    work = handle.get_work(first.work_id)
    assert work is not None
    assert work.state == "failed"
    assert work.terminal_reason == "attempts_exhausted"
    job = handle.get_job(_admit_last_job_id(handle, first.work_id), "alice")
    assert job is not None
    assert job.status == "failed"
    assert job.terminal_reason == "attempts_exhausted"


def _admit_last_job_id(handle, work_id: str) -> str:
    jobs = handle.list_jobs_any(limit=10)
    for job in jobs:
        if job.work_id == work_id:
            return job.id
    raise AssertionError("job for work not found")


def test_completion_is_idempotent_for_the_same_result(store):
    js, handle = store
    admission = _admit(js, handle)
    handle.acquire_worker_lock("w1")
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    ref = _fake_artifact(js, "art-res", "objects/re/sult")
    handle.register_artifact(ref)
    assert handle.complete_work(claim.work_id, claim.fencing_generation, result_artifact=ref) is True
    # At-least-once retry of the same publication is accepted.
    assert handle.complete_work(claim.work_id, claim.fencing_generation, result_artifact=ref) is True
    # A different result for completed work is a stale/conflicting publish.
    other = _fake_artifact(js, "art-other", "objects/ot/her")
    handle.register_artifact(other)
    with pytest.raises(js.StaleFencingError):
        handle.complete_work(claim.work_id, claim.fencing_generation, result_artifact=other)
    job = handle.get_job(admission.job_id, "alice")
    assert job is not None
    assert job.status == "completed"
    assert job.terminal_reason == "completed"


def test_completion_requires_registered_result_artifact(store):
    js, handle = store
    _admit(js, handle)
    handle.acquire_worker_lock("w1")
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    with pytest.raises(js.ArtifactNotRegistered):
        handle.complete_work(
            claim.work_id,
            claim.fencing_generation,
            result_artifact=("art-ghost", "objects/gh/ost", "c" * 64, 1),
        )


# ---------------------------------------------------------------------------
# Public status strings and terminal_reason
# ---------------------------------------------------------------------------


def test_public_status_vocabulary_is_preserved(store, clock):
    js, handle = store
    admission = _admit(js, handle)
    handle.acquire_worker_lock("w1", ttl_s=300)
    seen = {handle.get_job(admission.job_id, "alice").status}
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    for phase, expected in (
        ("downloading", "downloading"),
        ("transcribing", "transcribing"),
        ("aligning", "aligning"),
        ("formatting", "formatting"),
    ):
        handle.set_phase(claim.work_id, claim.fencing_generation, phase)
        job = handle.get_job(admission.job_id, "alice")
        assert job.status == expected
        seen.add(job.status)
    handle.begin_publish(claim.work_id, claim.fencing_generation)
    job = handle.get_job(admission.job_id, "alice")
    assert job.status == "formatting"  # publishing maps into the legacy set
    seen.add(job.status)
    handle.complete_work(claim.work_id, claim.fencing_generation)
    job = handle.get_job(admission.job_id, "alice")
    seen.add(job.status)
    assert job.status == "completed"
    assert job.internal_state == "completed"
    assert job.terminal_reason == "completed"
    assert seen <= set(PUBLIC_STATUSES)
    assert {"pending", "downloading", "transcribing", "aligning", "formatting", "completed"} <= seen


def test_failure_reports_additive_terminal_reason(store):
    js, handle = store
    admission = _admit(js, handle)
    handle.acquire_worker_lock("w1")
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    handle.fail_work(claim.work_id, claim.fencing_generation, error="stage exploded", terminal_reason="work_failed")
    job = handle.get_job(admission.job_id, "alice")
    assert job is not None
    assert job.status == "failed"
    assert job.internal_state == "failed"
    assert job.terminal_reason == "work_failed"
    assert job.error == "stage exploded"


# ---------------------------------------------------------------------------
# Cancellation (subscribers are independent)
# ---------------------------------------------------------------------------


def test_cancelling_one_subscriber_keeps_shared_work_alive(store):
    js, handle = store
    first = _admit(js, handle, work_key="shared")
    second = _admit(js, handle, owner="alice", work_key="shared")
    assert handle.cancel_job(first.job_id, "alice") is True
    work = handle.get_work(first.work_id)
    assert work is not None
    assert work.state == "queued"  # second subscriber still needs it
    cancelled = handle.get_job(first.job_id, "alice")
    assert cancelled.status == "failed"
    assert cancelled.internal_state == "cancelled"
    assert cancelled.terminal_reason == "cancelled_by_owner"
    pending = handle.get_job(second.job_id, "alice")
    assert pending.status == "pending"


def test_cancelling_last_subscriber_cancels_work(store):
    js, handle = store
    first = _admit(js, handle, work_key="solo")
    second = _admit(js, handle, owner="alice", work_key="solo")
    handle.cancel_job(first.job_id, "alice")
    assert handle.cancel_job(second.job_id, "alice") is True
    work = handle.get_work(first.work_id)
    assert work is not None
    assert work.state == "cancelled"
    assert work.terminal_reason == "no_active_subscribers"
    handle.acquire_worker_lock("w1")
    assert handle.claim_next(worker="w1") is None


def test_cancel_is_idempotent_and_terminal_safe(store, clock):
    js, handle = store
    admission = _admit(js, handle)
    handle.acquire_worker_lock("w1", ttl_s=300)
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    handle.complete_work(claim.work_id, claim.fencing_generation)
    assert handle.cancel_job(admission.job_id, "alice") is False  # already terminal


# ---------------------------------------------------------------------------
# Safe errors (no secrets stored)
# ---------------------------------------------------------------------------


def test_stored_errors_redact_secrets(store):
    js, handle = store
    admission = _admit(js, handle)
    handle.acquire_worker_lock("w1")
    claim = handle.claim_next(worker="w1")
    assert claim is not None
    handle.fail_work(
        claim.work_id,
        claim.fencing_generation,
        error="download failed: api_key=SUPERSECRET42 token: TOPSECRETTOKEN",
        terminal_reason="work_failed",
    )
    job = handle.get_job(admission.job_id, "alice")
    assert job is not None
    assert "SUPERSECRET42" not in (job.error or "")
    assert "TOPSECRETTOKEN" not in (job.error or "")
    assert "<redacted>" in (job.error or "")
    work = handle.get_work(claim.work_id)
    assert "SUPERSECRET42" not in (work.error or "")


def test_safe_error_bounds_length_and_strips_control_chars():
    js = _load()
    long_text = "x" * 5000 + "\x00\x07 boom"
    cleaned = js.safe_error(long_text)
    assert len(cleaned) <= js.MAX_ERROR_LENGTH
    assert "\x00" not in cleaned and "\x07" not in cleaned


# ---------------------------------------------------------------------------
# Concurrency races
# ---------------------------------------------------------------------------


def test_concurrent_claims_have_exactly_one_winner(tmp_path: Path, clock):
    """Two connections racing the same work item: one claimer wins."""
    js, handle_a = _store(tmp_path, clock)
    handle_b = js.JobStore(str(tmp_path / "jobs.sqlite3"), clock=clock.time,
                           lease_ttl_s=60, max_attempts=2, worker_lock_ttl_s=120,
                           queue_wait_deadline_s=300, processing_deadline_s=900,
                           job_retention_s=3600, result_retention_s=7200,
                           cache_count_cap=100, cache_byte_cap=10**9, sweep_grace_s=60)
    try:
        handle_a.acquire_worker_lock("w1", ttl_s=300)
        handle_a.acquire_worker_lock("w2", ttl_s=300)
        handle_a.release_worker_lock("w2")  # w2 needs its own lock row slot
        # Both workers hold the *same* lock name; give each its own claim via
        # sequential lock handoff is not required: claim_next checks the lock
        # owner, so run the race between two connections with one owner and
        # assert the item is claimed exactly once.
        handle_b.release_worker_lock("w1")
        handle_a.acquire_worker_lock("w1", ttl_s=300)
        admission = _admit(js, handle_a, work_key="race")
        results = []
        barrier = threading.Barrier(6)

        def _claim() -> None:
            barrier.wait(timeout=10)
            results.append(handle_a.claim_next(worker="w1"))

        def _claim_b() -> None:
            barrier.wait(timeout=10)
            results.append(handle_b.claim_next(worker="w1"))

        threads = [threading.Thread(target=_claim) for _ in range(3)]
        threads += [threading.Thread(target=_claim_b) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        winners = [claim for claim in results if claim is not None]
        assert len(winners) == 1, f"expected exactly one claim, got {len(winners)}"
        work = handle_a.get_work(admission.work_id)
        assert work is not None
        assert work.state == "claimed"
        assert work.attempts == 1
    finally:
        handle_b.close()
        handle_a.close()


def test_concurrent_admission_shares_one_work_item(tmp_path: Path, clock):
    js, handle_a = _store(tmp_path, clock)
    handle_b = js.JobStore(str(tmp_path / "jobs.sqlite3"), clock=clock.time,
                           lease_ttl_s=60, max_attempts=2, worker_lock_ttl_s=120,
                           queue_wait_deadline_s=300, processing_deadline_s=900,
                           job_retention_s=3600, result_retention_s=7200,
                           cache_count_cap=100, cache_byte_cap=10**9, sweep_grace_s=60)
    try:
        admissions = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(8)

        def _admit_from(store_handle) -> None:
            try:
                barrier.wait(timeout=10)
                admissions.append(_admit(js, store_handle, work_key="burst"))
            except BaseException as exc:  # noqa: BLE001 - recorded for assertion
                errors.append(exc)

        threads = [threading.Thread(target=_admit_from, args=(handle_a,)) for _ in range(4)]
        threads += [threading.Thread(target=_admit_from, args=(handle_b,)) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        assert not errors, f"concurrent admission raised: {errors}"
        assert len(admissions) == 8
        work_ids = {admission.work_id for admission in admissions}
        assert len(work_ids) == 1, f"dedup failed: {work_ids}"
        assert sum(1 for a in admissions if a.work_created) == 1
    finally:
        handle_b.close()
        handle_a.close()


# ---------------------------------------------------------------------------
# Cache entries and rate limits (supporting metadata)
# ---------------------------------------------------------------------------


def test_cache_entry_round_trip_and_misses(store, clock):
    js, handle = store
    entry = handle.put_cache_entry(
        scope="owner:alice",
        output_key="key-1",
        schema_fingerprint="s1",
        config_fingerprint="c1",
        model_fingerprint="m1",
        source_identity={"provider_recording_id": "vid-1"},
        checksum="d" * 64,
        size_bytes=1024,
        ttl_s=100,
    )
    assert entry.state == "verified"
    found = handle.get_cache_entry(scope="owner:alice", output_key="key-1")
    assert found is not None
    assert found.checksum == "d" * 64
    clock.advance(50)
    hit = handle.get_cache_entry(scope="owner:alice", output_key="key-1")
    assert hit is not None
    assert hit.accessed_at > found.accessed_at  # hit bumps access time
    clock.advance(60)  # past the 100s TTL
    assert handle.get_cache_entry(scope="owner:alice", output_key="key-1") is None
    # Different scope never sees the entry.
    assert handle.get_cache_entry(scope="owner:bob", output_key="key-1") is None


def test_untrusted_cache_entries_are_never_served(store):
    js, handle = store
    handle.put_cache_entry(
        scope="owner:alice",
        output_key="key-u",
        schema_fingerprint="s",
        config_fingerprint="c",
        model_fingerprint="m",
        source_identity="{}",
        checksum="e" * 64,
        size_bytes=10,
        trusted=False,
    )
    assert handle.get_cache_entry(scope="owner:alice", output_key="key-u") is None


def test_cache_entry_upsert_replaces_same_key(store, clock):
    js, handle = store
    for checksum in ("f" * 64, "0" * 64):
        handle.put_cache_entry(
            scope="owner:alice",
            output_key="key-x",
            schema_fingerprint="s",
            config_fingerprint="c",
            model_fingerprint="m",
            source_identity="{}",
            checksum=checksum,
            size_bytes=10,
        )
    found = handle.get_cache_entry(scope="owner:alice", output_key="key-x")
    assert found is not None
    assert found.checksum == "0" * 64


def test_rate_limit_window_and_reset(store, clock):
    js, handle = store
    decisions = [handle.rate_limit("alice:submit", limit=3, window_s=100) for _ in range(4)]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    denied = decisions[3]
    assert denied.retry_after_s > 0
    assert denied.count == 4
    clock.advance(101)
    assert handle.rate_limit("alice:submit", limit=3, window_s=100).allowed is True


# ---------------------------------------------------------------------------
# Limits resolve from the central config module
# ---------------------------------------------------------------------------


def test_limits_resolve_from_config_when_unspecified(tmp_path: Path, monkeypatch):
    """Unspecified limits come from ttml_fixer.config (the limits source)."""
    monkeypatch.setenv("TTML_FIXER_LEASE_TTL_S", "77")
    monkeypatch.setenv("TTML_FIXER_WORK_MAX_ATTEMPTS", "3")
    js = _load()
    handle = js.JobStore(str(tmp_path / "cfg.sqlite3"))
    try:
        assert handle.lease_ttl_s == 77
        assert handle.max_attempts == 3
    finally:
        handle.close()
