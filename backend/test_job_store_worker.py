"""Subprocess helper for job-store process tests (roadmap R2 durability).

This file doubles as a pytest module (it collects zero tests) and as the
worker script spawned by ``test_job_store_process.py`` through the
``test_support.process`` harness conventions.  When run as a script
(``python test_job_store_worker.py <command> ...``) it drives the real
``ttml_fixer.services.job_store`` in a separate OS process so crash, forced
kill, and restart behaviour is exercised against real process state.

Commands (line-buffered JSON output; every command prints its PID):

``admit --db P --owner O --work-key K --out F [--sleep S]``
    Durably admit a request, write ``{job_id, work_id, pid}`` to ``--out``
    (the acknowledgement), then optionally sleep until killed.
``claim --db P --worker W --out F [--sleep S] [--lock-ttl S] [--lease-ttl S]``
    Acquire the worker lock and claim the next work item, write
    ``{work_id, fencing_generation, attempts, pid}`` to ``--out``, then
    optionally sleep until killed (simulating a worker dying mid-execution).
``complete --db P --work-id I --fencing N [--result-ref R]``
    Attempt to publish a result for ``I`` at fencing generation ``N``.
    Exit 0 on success, 7 on :class:`StaleFencingError`, 8 on other errors.
``reconcile --db P --now T --out F``
    Run DB-side reconciliation and write the report as JSON to ``--out``.

The store is loaded through the package import path (the subprocess is not
under the offline guard; the modules involved are stdlib-only anyway).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

__all__ = ["main"]

EXIT_STALE_FENCING = 7
EXIT_OTHER_ERROR = 8


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _write_out(path: str, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="test_job_store_worker")
    sub = parser.add_subparsers(dest="command", required=True)

    p_admit = sub.add_parser("admit")
    p_admit.add_argument("--db", required=True)
    p_admit.add_argument("--owner", required=True)
    p_admit.add_argument("--work-key", required=True)
    p_admit.add_argument("--out", required=True)
    p_admit.add_argument("--sleep", type=float, default=0.0)

    p_claim = sub.add_parser("claim")
    p_claim.add_argument("--db", required=True)
    p_claim.add_argument("--worker", required=True)
    p_claim.add_argument("--out", required=True)
    p_claim.add_argument("--sleep", type=float, default=0.0)
    p_claim.add_argument("--lock-ttl", type=float, default=300.0)
    p_claim.add_argument("--lease-ttl", type=float, default=300.0)

    p_complete = sub.add_parser("complete")
    p_complete.add_argument("--db", required=True)
    p_complete.add_argument("--work-id", required=True)
    p_complete.add_argument("--fencing", type=int, required=True)
    p_complete.add_argument("--result-ref", default=None)

    p_reconcile = sub.add_parser("reconcile")
    p_reconcile.add_argument("--db", required=True)
    p_reconcile.add_argument("--now", type=float, default=None)
    p_reconcile.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    from ttml_fixer.services import job_store

    pid = os.getpid()

    if args.command == "admit":
        store = job_store.JobStore(args.db)
        try:
            admission = store.admit_job(owner=args.owner, work_key=args.work_key)
            # Acknowledgement is only emitted once the request, (optional)
            # input artifact reference, and queue admission are durable.
            _write_out(
                args.out,
                {
                    "job_id": admission.job_id,
                    "work_id": admission.work_id,
                    "work_created": admission.work_created,
                    "pid": pid,
                },
            )
            _emit({"status": "admitted", "pid": pid, "job_id": admission.job_id})
            if args.sleep > 0:
                time.sleep(args.sleep)
            return 0
        finally:
            store.close()

    if args.command == "claim":
        store = job_store.JobStore(args.db)
        try:
            lock = store.acquire_worker_lock(args.worker, ttl_s=args.lock_ttl)
            if lock is None:
                _emit({"status": "lock-denied", "pid": pid})
                return 5
            claim = store.claim_next(worker=args.worker, lease_ttl_s=args.lease_ttl)
            if claim is None:
                _emit({"status": "nothing-to-claim", "pid": pid})
                return 6
            _write_out(
                args.out,
                {
                    "work_id": claim.work_id,
                    "fencing_generation": claim.fencing_generation,
                    "attempts": claim.work.attempts,
                    "pid": pid,
                },
            )
            _emit({"status": "claimed", "pid": pid, "work_id": claim.work_id})
            if args.sleep > 0:
                time.sleep(args.sleep)
            return 0
        finally:
            store.close()

    if args.command == "complete":
        store = job_store.JobStore(args.db)
        try:
            try:
                ok = store.complete_work(
                    args.work_id,
                    args.fencing,
                    result_ref=args.result_ref,
                )
            except job_store.StaleFencingError as exc:
                _emit({"status": "stale", "pid": pid, "error": str(exc)})
                return EXIT_STALE_FENCING
            except job_store.JobStoreError as exc:
                _emit({"status": "error", "pid": pid, "error": str(exc)})
                return EXIT_OTHER_ERROR
            _emit({"status": "completed", "pid": pid, "ok": ok})
            return 0
        finally:
            store.close()

    if args.command == "reconcile":
        store = job_store.JobStore(args.db)
        try:
            report = store.reconcile(now=args.now)
            _write_out(
                args.out,
                {
                    "requeued": list(report.requeued),
                    "failed_attempts_exhausted": list(report.failed_attempts_exhausted),
                    "input_missing": list(report.input_missing),
                    "expired_jobs": list(report.expired_jobs),
                    "finalized_publications": list(report.finalized_publications),
                    "total": report.total,
                    "pid": pid,
                },
            )
            _emit({"status": "reconciled", "pid": pid, "total": report.total})
            return 0
        finally:
            store.close()

    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
