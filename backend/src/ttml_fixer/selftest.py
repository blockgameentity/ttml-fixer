"""Synthetic, isolated service scenario runner (never loads models or media)."""

from __future__ import annotations

import argparse
import http.client
import json
import multiprocessing
import os
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .services import admission as admission_mod
from .services.artifact_store import ArtifactStore, SpoolCapacityError
from .services.job_store import JobStore


class _Clock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.value = start

    def time(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class _Limits:
    max_upload_bytes = 1024 * 1024
    max_active_per_principal = 100
    max_queued_work = 96
    max_subscribers = 256


def _open_store(db_path: Path, clock: _Clock) -> JobStore:
    return JobStore(
        str(db_path),
        clock=clock.time,
        lease_ttl_s=10,
        max_attempts=2,
        worker_lock_ttl_s=10,
        queue_wait_deadline_s=600,
        processing_deadline_s=900,
        job_retention_s=3600,
        result_retention_s=3600,
        cache_count_cap=64,
        cache_byte_cap=1_000_000,
        sweep_grace_s=30,
    )


def _dead_worker_claim(db_path: str, now: float, connection: Any) -> None:
    """Claim one item and terminate without releasing the lease or lock."""
    store = JobStore(
        db_path,
        lease_ttl_s=10,
        max_attempts=2,
        worker_lock_ttl_s=10,
        queue_wait_deadline_s=600,
        processing_deadline_s=900,
        job_retention_s=3600,
        result_retention_s=3600,
        cache_count_cap=64,
        cache_byte_cap=1_000_000,
        sweep_grace_s=30,
    )
    lock = store.acquire_worker_lock("selftest-dead-worker", now=now, ttl_s=10)
    if lock is None:
        os._exit(71)
    claim = store.claim_next(
        worker="selftest-dead-worker", now=now, lease_ttl_s=10
    )
    if claim is None:
        os._exit(72)
    connection.send_bytes(claim.work_id.encode("ascii"))
    os._exit(73)


def _run_api_process(state_dir: str, db_path: str, spool_dir: str, port: int) -> None:
    """Run the real enqueue-only ASGI app against isolated scenario storage."""
    os.environ.update(
        {
            "TTML_FIXER_PROFILE": "homelab-cpu",
            "TTML_FIXER_EXECUTION_MODE": "worker",
            "TTML_FIXER_PUBLIC_INSTANCE": "false",
            "TTML_FIXER_STATE_DIR": state_dir,
            "TTML_FIXER_DB_PATH": db_path,
            "TTML_FIXER_SPOOL_DIR": spool_dir,
            "TTML_FIXER_MOCK_MODELS": "true",
            "TTML_FIXER_AUTO_DOWNLOAD": "false",
            "TTML_FIXER_PRELOAD_MODELS": "false",
        }
    )
    import uvicorn

    from .main import app

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="critical",
        log_config=None,
        access_log=False,
    )


def _probe_api_restart(
    root: Path, db_path: Path, job_id: str, owner: str
) -> None:
    """Start a fresh API process and verify an earlier durable job by HTTP."""
    state_dir = root / "state"
    spool_dir = state_dir / "spool"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    process = multiprocessing.get_context("spawn").Process(
        target=_run_api_process,
        args=(str(state_dir), str(db_path), str(spool_dir), port),
        name="ttml-selftest-api-restart",
    )
    process.start()
    try:
        deadline = time.monotonic() + 30
        response_data: dict[str, Any] | None = None
        while time.monotonic() < deadline and process.is_alive():
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
            try:
                connection.request(
                    "GET",
                    f"/api/status/{job_id}",
                    headers={"X-TTML-Fixer-Principal": owner},
                )
                response = connection.getresponse()
                if response.status == 200:
                    response_data = json.loads(response.read(64 * 1024))
                    break
                raise AssertionError("restarted API rejected a persisted owner job")
            except (OSError, TimeoutError, http.client.HTTPException):
                process.join(timeout=0.05)
            finally:
                connection.close()
        if response_data is None or response_data.get("id") != job_id:
            raise AssertionError("restarted API could not poll persisted job state")
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
    if process.exitcode not in (0, -15, 1):
        raise AssertionError("synthetic API restart process exited unexpectedly")


def _scenario(request_count: int) -> dict[str, Any]:
    """Run a 1k+ request synthetic admission/recovery/load scenario."""
    clock = _Clock(start=time.time())
    principals = ("scenario-a", "scenario-b", "scenario-c")

    with tempfile.TemporaryDirectory(prefix="ttml-fixer-selftest-") as temp_dir:
        root = Path(temp_dir)
        db_path = root / "state" / "jobs.sqlite3"
        spool = ArtifactStore(
            root / "state" / "spool",
            spool_max_bytes=64 * 1024,
            disk_reserve_bytes=0,
            clock=clock.time,
        )
        store = _open_store(db_path, clock)
        controller = admission_mod.AdmissionController(
            store, spool, settings=_Limits(), clock=clock.time
        )
        admissions: list[tuple[str, str, str, bool]] = []
        rejected = 0
        peak_queue = 0
        peak_subscribers = 0
        peak_per_principal = 0
        duplicate_joins = 0
        api_restarts = 0
        try:
            for index in range(request_count):
                owner = principals[index % len(principals)]
                if index % 5 == 0:
                    work_key = f"unique:{index}"
                else:
                    work_key = f"shared:{owner}:{index % 8}"
                try:
                    result = controller.admit(
                        principal=owner,
                        work_key=work_key,
                        kind="search",
                        request_key=f"selftest-request-{index}",
                        presentation={"synthetic": True},
                        normalized_inputs={"mode": "synthetic", "key": work_key},
                        scope=owner,
                    )
                except admission_mod.AdmissionError:
                    rejected += 1
                else:
                    admissions.append((result.job_id, owner, result.work_id or "", result.work_created))
                    duplicate_joins += int(not result.work_created)
                queue = store.queue_metrics(now=clock.time())
                peak_queue = max(peak_queue, int(queue["depth"]))
                active = store.active_jobs()
                peak_subscribers = max(peak_subscribers, active)
                peak_per_principal = max(
                    peak_per_principal,
                    *(store.active_jobs(owner) for owner in principals),
                )

                if index == request_count // 2 - 1:
                    # Start a fresh enqueue-only API process against the same
                    # SQLite/spool volumes, then reopen the coordinator handle.
                    store.close()
                    if admissions:
                        _probe_api_restart(root, db_path, admissions[0][0], admissions[0][1])
                    store = _open_store(db_path, clock)
                    controller = admission_mod.AdmissionController(
                        store, spool, settings=_Limits(), clock=clock.time
                    )
                    api_restarts += 1
                    for job_id, job_owner, _work_id, _created in admissions[:24]:
                        if store.get_job(job_id, job_owner) is None:
                            raise AssertionError("admitted job vanished across API restart")

            if not admissions or len({item[1] for item in admissions}) != 3:
                raise AssertionError("scenario did not admit requests for all principals")
            if rejected < 1 or duplicate_joins < 1:
                raise AssertionError("scenario did not exercise overload and single-flight")
            if peak_queue > _Limits.max_queued_work:
                raise AssertionError("unique queue exceeded its configured limit")
            if peak_subscribers > _Limits.max_subscribers:
                raise AssertionError("subscriber count exceeded its configured limit")
            if peak_per_principal > _Limits.max_active_per_principal:
                raise AssertionError("principal active count exceeded its configured limit")

            spool_cap_rejected = False
            try:
                spool.reserve(64 * 1024 + 1)
            except SpoolCapacityError:
                spool_cap_rejected = True
            if not spool_cap_rejected:
                raise AssertionError("spool cap did not reject oversized synthetic input")

            # Detach one subscriber per owner while preserving shared work.
            cancelled = 0
            detached_work: set[str] = set()
            for owner in principals:
                candidate = next(
                    (item for item in admissions if item[1] == owner and not item[3]),
                    None,
                )
                if candidate is not None:
                    job_id, _, work_id, _ = candidate
                    if store.cancel_job(job_id, owner):
                        cancelled += 1
                        detached_work.add(work_id)
            if cancelled < 1:
                raise AssertionError("scenario did not exercise subscriber cancellation")

            # Model a worker process dying after a committed lease claim.
            context = multiprocessing.get_context("spawn")
            parent_pipe, child_pipe = context.Pipe(duplex=False)
            process = context.Process(
                target=_dead_worker_claim,
                args=(str(db_path), clock.time(), child_pipe),
                name="ttml-selftest-dead-worker",
            )
            process.start()
            child_pipe.close()
            if not parent_pipe.poll(30):
                process.join(timeout=1)
                if process.is_alive():
                    process.kill()
                process.join(timeout=5)
                parent_pipe.close()
                raise AssertionError("synthetic worker death process timed out")
            dead_work_id = parent_pipe.recv_bytes().decode("ascii")
            parent_pipe.close()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
                raise AssertionError("synthetic worker did not terminate after claim")
            if process.exitcode != 73:
                raise AssertionError("synthetic worker did not die after claiming work")
            clock.advance(11)
            recovery = store.reconcile(now=clock.time())
            if dead_work_id not in recovery.requeued:
                raise AssertionError("stale worker lease was not recovered")

            lock = store.acquire_worker_lock(
                "selftest-live-worker", now=clock.time(), ttl_s=30
            )
            if lock is None:
                raise AssertionError("replacement synthetic worker could not acquire lock")
            first_scopes: list[str] = []
            processed = 0
            while True:
                claimed = store.claim_next(
                    worker="selftest-live-worker",
                    now=clock.time(),
                    lease_ttl_s=30,
                )
                if claimed is None:
                    break
                if len(first_scopes) < 3:
                    first_scopes.append(claimed.work.scope)
                # This is a fake inference result reference, not audio or TTML.
                if not store.complete_work(
                    claimed.work_id,
                    claimed.fencing_generation,
                    result_ref="synthetic:selftest-complete",
                    now=clock.time(),
                ):
                    raise AssertionError("fake worker completion was not committed")
                processed += 1
            if len(set(first_scopes)) < 3:
                raise AssertionError("round-robin worker scheduling was not fair")

            final_counts = store.counts()
            job_states = final_counts.get("jobs", {})
            terminal_jobs = sum(
                count
                for state, count in job_states.items()
                if state in {"completed", "cancelled", "failed", "expired"}
            )
            if terminal_jobs != len(admissions):
                raise AssertionError("not every accepted job reached a terminal state")
            if peak_queue > _Limits.max_queued_work or processed < 1:
                raise AssertionError("configured queue bounds or completion accounting failed")

            for job_id, owner, _work_id, _created in admissions[:32]:
                if store.get_job(job_id, owner) is None:
                    raise AssertionError("poll/reconnect could not rediscover a durable job")

            return {
                "scenario": "cpu-shared-service",
                "passed": True,
                "synthetic_only": True,
                "requests": request_count,
                "principals": len(principals),
                "accepted": len(admissions),
                "rejected_overload": rejected,
                "unique_work_items": len({item[2] for item in admissions}),
                "singleflight_joins": duplicate_joins,
                "peak_queued_work": peak_queue,
                "queue_limit": _Limits.max_queued_work,
                "peak_active_subscribers": peak_subscribers,
                "subscriber_limit": _Limits.max_subscribers,
                "peak_active_per_principal": peak_per_principal,
                "principal_limit": _Limits.max_active_per_principal,
                "cancelled_subscriptions": cancelled,
                "detached_shared_work_items": len(detached_work),
                "api_restarts": api_restarts,
                "worker_death_exit_code": process.exitcode,
                "worker_recovered_work_items": len(recovery.requeued),
                "fake_completed_work_items": processed,
                "terminal_jobs": terminal_jobs,
                "fair_principals_in_first_three_claims": len(set(first_scopes)),
                "spool_limit_bytes": 64 * 1024,
                "real_media_or_models_used": False,
                "throughput_claimed": False,
            }
        finally:
            store.close()


def run_scenario(name: str, request_count: int = 1000) -> dict[str, Any]:
    if name != "cpu-shared-service":
        raise ValueError("unknown synthetic scenario")
    if request_count < 1000:
        raise ValueError("the shared-service scenario requires at least 1000 requests")
    return _scenario(request_count)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="cpu-shared-service")
    parser.add_argument("--requests", type=int, default=1000)
    args = parser.parse_args(argv)
    try:
        report = run_scenario(args.scenario, args.requests)
        print(json.dumps(report, sort_keys=True, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "scenario": args.scenario,
                    "passed": False,
                    "error_type": type(exc).__name__,
                    "synthetic_only": True,
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            file=sys.stdout,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
