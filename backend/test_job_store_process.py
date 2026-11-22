"""Real-process durability tests for the job store (roadmap R2 acceptance).

Spawned through the ``test_support.process`` harness conventions (bounded
waits, kill-only termination, PID capture) against real OS processes running
``test_job_store_worker.py``:

* acknowledged jobs survive a worker kill and stay discoverable after
  restart (or are explicitly terminal);
* a killed worker's claim is reclaimed and completable by a new worker;
* a stale attempt cannot publish after a restart takeover (fencing);
* a second OS process cannot claim while another holds the worker lock.

``test_support.process.WorkerHandle`` is hardwired to ``fake_worker.py``
(which this task must not extend), so the harness's handle/wait/pid/kill API
is reused via a tiny argv override pointing at the job-store worker script.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from test_support import loader, process

# Every test in this module must run offline in the parent process.
pytestmark = pytest.mark.usefixtures("offline_guard")

WORKER_SCRIPT = Path(__file__).resolve().parent / "test_job_store_worker.py"
SRC_DIR = Path(__file__).resolve().parent / "src"


class _StoreWorker(process.WorkerHandle):
    """``WorkerHandle`` semantics, aimed at the job-store worker script."""

    def __init__(self, *command: str, timeout: float = 30.0) -> None:
        super().__init__(*command, timeout=timeout, env={"PYTHONPATH": str(SRC_DIR)})

    @property
    def argv(self) -> tuple[str, ...]:
        return (sys.executable, str(WORKER_SCRIPT), *self.command)


def _js():
    return loader.load_service("job_store")


def _open_store(db_path: Path):
    return _js().JobStore(str(db_path))


def _read_out(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_acknowledged_jobs_survive_worker_kill_and_restart(tmp_path: Path):
    """Durability gate: an acknowledged job is discoverable after a kill."""
    db = tmp_path / "jobs.sqlite3"
    ack = tmp_path / "ack.json"
    handle = _StoreWorker(
        "admit", "--db", str(db), "--owner", "alice", "--work-key", "wk-1",
        "--out", str(ack), "--sleep", "60",
    ).spawn()
    assert process.wait_for_path(ack, timeout=20), "acknowledgement never arrived"
    result = handle.wait_killed()
    assert result.pid is not None and result.pid > 0

    # "Restart": a fresh store over the same database file.
    store = _open_store(db)
    try:
        record = _read_out(ack)
        job = store.get_job(record["job_id"], "alice")
        assert job is not None, "acknowledged job vanished after restart"
        assert job.status == "pending"
        assert not job.is_terminal  # still discoverable queued work
        work = store.get_work(record["work_id"])
        assert work is not None
        assert work.state == "queued"
    finally:
        store.close()


def test_killed_worker_claim_is_reclaimed_and_completable(tmp_path: Path):
    db = tmp_path / "jobs.sqlite3"
    ack = tmp_path / "ack.json"
    claim_out = tmp_path / "claim.json"
    # Acknowledge a job, then let a worker claim it and die mid-execution.
    handle_admit = _StoreWorker(
        "admit", "--db", str(db), "--owner", "alice", "--work-key", "wk-1",
        "--out", str(ack),
    ).spawn()
    assert handle_admit.wait(timeout=30).ok
    assert process.wait_for_path(ack, timeout=20)

    handle_claim = _StoreWorker(
        "claim", "--db", str(db), "--worker", "w1", "--out", str(claim_out),
        "--lock-ttl", "1", "--lease-ttl", "1", "--sleep", "60",
    ).spawn()
    assert process.wait_for_path(claim_out, timeout=20)
    killed = handle_claim.wait_killed()
    assert killed.pid is not None
    claim_record = _read_out(claim_out)

    # Restart: reconcile with an explicit later time reclaims the stale lease.
    store = _open_store(db)
    try:
        later = time.time() + 1000
        report = store.reconcile(now=later)
        assert report.requeued == (claim_record["work_id"],)
        store.acquire_worker_lock("w2", ttl_s=300, now=later)
        claim = store.claim_next(worker="w2", now=later)
        assert claim is not None
        assert claim.work_id == claim_record["work_id"]
        assert claim.fencing_generation > claim_record["fencing_generation"]
        assert store.complete_work(claim.work_id, claim.fencing_generation, now=later) is True
        job = store.get_job(_read_out(ack)["job_id"], "alice")
        assert job.status == "completed"
    finally:
        store.close()


def test_stale_attempt_cannot_publish_after_restart_takeover(tmp_path: Path):
    db = tmp_path / "jobs.sqlite3"
    ack = tmp_path / "ack.json"
    claim_out = tmp_path / "claim.json"
    handle_admit = _StoreWorker(
        "admit", "--db", str(db), "--owner", "alice", "--work-key", "wk-1",
        "--out", str(ack),
    ).spawn()
    assert handle_admit.wait(timeout=30).ok

    handle_claim = _StoreWorker(
        "claim", "--db", str(db), "--worker", "w1", "--out", str(claim_out),
        "--lock-ttl", "1", "--lease-ttl", "1", "--sleep", "60",
    ).spawn()
    assert process.wait_for_path(claim_out, timeout=20)
    handle_claim.wait_killed()
    claim_record = _read_out(claim_out)

    store = _open_store(db)
    try:
        later = time.time() + 1000
        store.reconcile(now=later)
        store.acquire_worker_lock("w2", ttl_s=300, now=later)
        fresh = store.claim_next(worker="w2", now=later)
        assert fresh is not None
    finally:
        store.close()

    # The dead worker's last words: publish with the old fencing generation.
    stale = _StoreWorker(
        "complete", "--db", str(db), "--work-id", claim_record["work_id"],
        "--fencing", str(claim_record["fencing_generation"]),
        "--result-ref", "stale-result",
    )
    stale_result = stale.spawn().wait()
    assert stale_result.returncode == 7, stale_result.stdout  # StaleFencingError
    stale_lines = stale_result.json_lines()
    assert stale_lines and stale_lines[-1]["status"] == "stale"

    # The replacement's publication still succeeds afterwards.
    store = _open_store(db)
    try:
        ok = store.complete_work(
            fresh.work_id, fresh.fencing_generation, result_ref="fresh", now=later
        )
        assert ok is True
    finally:
        store.close()


def test_second_process_cannot_claim_while_lock_is_held(tmp_path: Path):
    db = tmp_path / "jobs.sqlite3"
    ack = tmp_path / "ack.json"
    claim_out = tmp_path / "claim.json"
    handle_admit = _StoreWorker(
        "admit", "--db", str(db), "--owner", "alice", "--work-key", "wk-1",
        "--out", str(ack),
    ).spawn()
    assert handle_admit.wait(timeout=30).ok

    holder = _StoreWorker(
        "claim", "--db", str(db), "--worker", "w1", "--out", str(claim_out),
        "--lock-ttl", "300", "--lease-ttl", "300", "--sleep", "60",
    ).spawn()
    assert process.wait_for_path(claim_out, timeout=20)
    try:
        rival = _StoreWorker(
            "claim", "--db", str(db), "--worker", "w2", "--out", str(tmp_path / "no.json"),
            "--lock-ttl", "300", "--lease-ttl", "300",
        ).spawn()
        rival_result = rival.wait()
        assert rival_result.returncode == 5  # lock denied: second worker must not claim
    finally:
        holder.wait_killed()


def test_every_acknowledged_job_is_discoverable_or_explicitly_terminal(tmp_path: Path):
    """Full durability accounting across a kill and a restart."""
    db = tmp_path / "jobs.sqlite3"
    acks = []
    for index in range(3):
        out = tmp_path / f"ack-{index}.json"
        acks.append(out)
        handle = _StoreWorker(
            "admit", "--db", str(db), "--owner", f"user-{index}",
            "--work-key", f"wk-{index}", "--out", str(out), "--sleep", "60",
        ).spawn()
        assert process.wait_for_path(out, timeout=20), f"job {index} not acknowledged"
        handle.wait_killed()  # the API/worker dies right after acknowledging

    # A claim for job 0 dies mid-execution before the restart.
    claim_out = tmp_path / "claim.json"
    claimant = _StoreWorker(
        "claim", "--db", str(db), "--worker", "w1", "--out", str(claim_out),
        "--lock-ttl", "1", "--lease-ttl", "1", "--sleep", "60",
    ).spawn()
    assert process.wait_for_path(claim_out, timeout=20)
    claimant.wait_killed()

    # Restart with reconciliation.
    store = _open_store(db)
    try:
        store.reconcile(now=time.time() + 1000)
        for index, out in enumerate(acks):
            record = _read_out(out)
            job = store.get_job(record["job_id"], f"user-{index}")
            assert job is not None, f"acknowledged job {index} vanished"
            assert job.status in (
                "pending", "downloading", "transcribing", "aligning",
                "formatting", "completed", "failed",
            )
            if job.is_terminal:
                assert job.terminal_reason, "terminal job lacks terminal_reason"
            else:
                work = store.get_work(record["work_id"])
                assert work is not None, f"queued job {index} lost its work"
                assert work.state in ("queued", "claimed", "running", "publishing")
    finally:
        store.close()
