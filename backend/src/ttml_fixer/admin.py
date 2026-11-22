"""Maintenance/status CLI for the durable job store (roadmap R2.5).

Run with ``python -m ttml_fixer.admin --help``.  The whole path is
**torch-free**: this module imports stdlib, :mod:`ttml_fixer.config`, and
:mod:`ttml_fixer.services.job_store`; token commands lazily import
:mod:`ttml_fixer.services.api_tokens`.  Both services are stdlib-only, so
maintenance never loads a model stack or downloads weights.  A regression test
proves no blocked model module is ever imported here.

Commands
--------

``status``
    Schema version, configured state paths, row counts by state, and the
    single-host worker ownership lock.
``jobs [--owner] [--status] [--internal-state] [--limit]``
    Bounded job listing (owner filter available).
``job JOB_ID``
    One job record (admin view; normal API reads stay owner-checked).
``reconcile [--now T] [--dry-run] [--verify-artifacts]``
    Startup reconciliation: queued jobs rediscovered, stale leases reclaimed
    with bounded attempts, interrupted publications resolved, completed
    outputs published, missing inputs made explicit terminal errors.
    ``--verify-artifacts`` additionally checks artifact files on disk through
    ``services/artifact_store.py`` (optional, stdlib-only) and treats missing
    or corrupt files as missing inputs.  ``--dry-run`` reports without
    committing.
``prune [--now T] [--dry-run] ...``
    Expiry/count/byte pruning with reference checks.  Never deletes active or
    referenced rows.  Reports the artifact refs now marked sweepable so the
    filesystem sweep can reclaim their files.
``migrate``
    Run/verify the versioned schema migrations (idempotent).
``token-provision --owner OWNER``
    Create a high-entropy API bearer token.  The new token is printed once;
    only its SHA-256 hash is stored.
``token-revoke --token-id ID``
    Revoke a token by its public ID; the bearer value is never requested.

All commands accept ``--json`` for machine-readable output. ``--db PATH``
overrides ``TTML_FIXER_DB_PATH`` and ``--api-token-db PATH`` (alias
``--token-db``) overrides ``TTML_FIXER_API_TOKEN_DB``.  The API token DB
defaults to ``api_tokens.sqlite3`` under the configured state directory.
Errors are safe: no secrets or credentials are printed except the one-time
token returned by ``token-provision``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, TextIO

from ttml_fixer import config
from ttml_fixer.services.job_store import (
    ArtifactRef,
    JobRecord,
    JobStore,
    PruneReport,
    ReconcileReport,
)

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ttml_fixer.admin",
        description=(
            "TTML Fixer job-store and API-token maintenance (no models loaded)."
        ),
    )
    parser.add_argument(
        "--db",
        default=None,
        help="override the SQLite database path (default: TTML_FIXER_DB_PATH)",
    )
    parser.add_argument(
        "--api-token-db",
        "--token-db",
        dest="api_token_db",
        default=None,
        help=(
            "override the API token SQLite path "
            "(default: TTML_FIXER_API_TOKEN_DB or state-dir/api_tokens.sqlite3)"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON instead of human-readable text",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="schema version, paths, counts, worker lock")

    p_jobs = sub.add_parser("jobs", help="list jobs (bounded)")
    p_jobs.add_argument("--owner", default=None, help="only this principal's jobs")
    p_jobs.add_argument("--status", default=None, help="filter by public status")
    p_jobs.add_argument(
        "--internal-state", default=None, help="filter by internal state"
    )
    p_jobs.add_argument("--limit", type=int, default=50, help="max rows (default 50)")

    p_job = sub.add_parser("job", help="show one job record")
    p_job.add_argument("job_id", help="public job id")

    p_rec = sub.add_parser(
        "reconcile", help="recover queued/stale/interrupted state (DB side)"
    )
    p_rec.add_argument(
        "--now", type=float, default=None, help="override the current unix time"
    )
    p_rec.add_argument(
        "--dry-run", action="store_true", help="report without committing"
    )
    p_rec.add_argument(
        "--verify-artifacts",
        action="store_true",
        help="also verify artifact files via services/artifact_store.py",
    )

    p_prune = sub.add_parser("prune", help="retention/count/byte pruning")
    p_prune.add_argument(
        "--now", type=float, default=None, help="override the current unix time"
    )
    p_prune.add_argument(
        "--dry-run", action="store_true", help="report without committing"
    )
    p_prune.add_argument("--job-ttl", type=float, default=None, help="job metadata TTL")
    p_prune.add_argument("--result-ttl", type=float, default=None, help="result TTL")
    p_prune.add_argument("--count-cap", type=int, default=None, help="cache entry cap")
    p_prune.add_argument("--byte-cap", type=int, default=None, help="cache byte cap")
    p_prune.add_argument(
        "--grace", type=float, default=None, help="artifact sweep grace seconds"
    )

    sub.add_parser("migrate", help="apply versioned schema migrations (idempotent)")

    p_token_provision = sub.add_parser(
        "token-provision", help="provision an owner-scoped API bearer token"
    )
    p_token_provision.add_argument(
        "--owner", required=True, help="identity that owns the new token"
    )

    p_token_revoke = sub.add_parser(
        "token-revoke", help="revoke a token by its public token ID"
    )
    p_token_revoke.add_argument(
        "--token-id", required=True, help="public token ID (not the bearer value)"
    )
    return parser


def _db_path(args: argparse.Namespace) -> str:
    if args.db:
        return str(args.db)
    return config.resolve_state_paths()["db_path"]


def _api_token_db_path(args: argparse.Namespace) -> str:
    if args.api_token_db is not None:
        return str(Path(args.api_token_db).expanduser())
    env_path = os.environ.get("TTML_FIXER_API_TOKEN_DB")
    if env_path:
        return str(Path(env_path).expanduser())
    state_dir = config.resolve_state_paths()["state_dir"]
    return str(Path(state_dir) / "api_tokens.sqlite3")


def _emit(payload: Any, *, as_json: bool, stdout: TextIO) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=_json_default), file=stdout)
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, (dict, list)):
                print(f"{key}:", file=stdout)
                print(
                    json.dumps(value, indent=2, sort_keys=True, default=_json_default),
                    file=stdout,
                )
            else:
                print(f"{key}: {value}", file=stdout)
        return
    print(payload, file=stdout)


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, ArtifactRef):
        return asdict(obj)
    if isinstance(obj, tuple):
        return list(obj)
    return str(obj)


def _artifact_verifier(
    enabled: bool,
) -> Callable[[ArtifactRef], bool] | None:
    """Optional filesystem verification through the artifact module.

    ``artifact_store.verify`` accepts the sibling module's ``ArtifactRef``;
    this store passes its own structurally identical record, so the call is
    duck-typed at this single documented boundary.
    """
    if not enabled:
        return None
    from ttml_fixer.services import artifact_store

    store = artifact_store.ArtifactStore(config.resolve_state_paths()["spool_dir"])
    verifier: Any = store.verify

    def _verify(ref: ArtifactRef) -> bool:
        return bool(verifier(ref))

    return _verify


def _reconcile_payload(report: ReconcileReport) -> dict[str, Any]:
    data = asdict(report)
    data["total_changes"] = report.total
    return data


def _prune_payload(report: PruneReport) -> dict[str, Any]:
    data = asdict(report)
    data["sweepable_artifacts"] = [
        {"id": ref.id, "path_token": ref.path_token, "size": ref.size}
        for ref in report.sweepable_artifacts
    ]
    return data


def _job_payload(job: JobRecord) -> dict[str, Any]:
    return asdict(job)


def main(
    argv: Sequence[str] | None = None,
    stdout: TextIO | None = None,
) -> int:
    """CLI entry point (also used directly by tests)."""
    out = sys.stdout if stdout is None else stdout
    parser = build_parser()
    args = parser.parse_args(argv)

    db_path = _db_path(args)
    if args.command == "token-provision":
        from ttml_fixer.services.api_tokens import ApiTokenStore

        provisioned = ApiTokenStore(_api_token_db_path(args)).provision(args.owner)
        _emit(
            {
                "token_id": provisioned.token_id,
                "owner": provisioned.owner,
                "token": provisioned.token,
                "created_at": provisioned.created_at,
            },
            as_json=args.json,
            stdout=out,
        )
        return 0

    if args.command == "token-revoke":
        from ttml_fixer.services.api_tokens import ApiTokenStore

        revoked = ApiTokenStore(_api_token_db_path(args)).revoke(args.token_id)
        _emit({"revoked": revoked}, as_json=args.json, stdout=out)
        return 0

    if args.command == "jobs":
        if args.status is not None and args.status not in (
            "pending",
            "downloading",
            "transcribing",
            "aligning",
            "formatting",
            "completed",
            "failed",
        ):
            parser.error(f"unknown public status {args.status!r}")
        with JobStore(db_path) as store:
            jobs = store.list_jobs_any(
                owner=args.owner,
                status=args.status,
                internal_state=args.internal_state,
                limit=args.limit,
            )
        payload: Any = [_job_payload(job) for job in jobs]
        if not args.json:
            for item in payload:
                print(
                    f"{item['id']} owner={item['owner']} status={item['status']} "
                    f"internal={item['internal_state']} "
                    f"reason={item['terminal_reason']}",
                    file=out,
                )
            print(f"{len(payload)} job(s)", file=out)
        else:
            _emit(payload, as_json=True, stdout=out)
        return 0

    if args.command == "job":
        with JobStore(db_path) as store:
            job = store.get_job_any(args.job_id)
        if job is None:
            print(f"job {args.job_id} not found", file=out)
            return 1
        _emit(_job_payload(job), as_json=args.json, stdout=out)
        return 0

    if args.command == "status":
        with JobStore(db_path) as store:
            payload = {
                "db_path": store.db_path,
                "schema_version": store.schema_version,
                "state_paths": config.resolve_state_paths(),
                "counts": store.counts(),
                "worker_lock": store.worker_lock_status(),
                "limits": {
                    "lease_ttl_s": store.lease_ttl_s,
                    "work_max_attempts": store.max_attempts,
                    "worker_lock_ttl_s": store.worker_lock_ttl_s,
                    "queue_wait_deadline_s": store.queue_wait_deadline_s,
                    "processing_deadline_s": store.processing_deadline_s,
                    "job_retention_s": store.job_retention_s,
                    "result_retention_s": store.result_retention_s,
                    "cache_entry_count_cap": store.cache_count_cap,
                    "cache_byte_cap": store.cache_byte_cap,
                    "artifact_sweep_grace_s": store.sweep_grace_s,
                },
            }
        _emit(payload, as_json=args.json, stdout=out)
        return 0

    if args.command == "migrate":
        with JobStore(db_path) as store:
            version = store.schema_version
        _emit(
            {"db_path": db_path, "schema_version": version, "migrated": True},
            as_json=args.json,
            stdout=out,
        )
        return 0

    if args.command == "reconcile":
        verify = _artifact_verifier(args.verify_artifacts)
        with JobStore(db_path) as store:
            report = store.reconcile(now=args.now, verify_artifact=verify, dry_run=args.dry_run)
        _emit(_reconcile_payload(report), as_json=args.json, stdout=out)
        return 0

    if args.command == "prune":
        with JobStore(db_path) as store:
            report = store.prune(
                now=args.now,
                dry_run=args.dry_run,
                job_ttl_s=args.job_ttl,
                result_ttl_s=args.result_ttl,
                cache_count_cap=args.count_cap,
                cache_byte_cap=args.byte_cap,
                sweep_grace_s=args.grace,
            )
        _emit(_prune_payload(report), as_json=args.json, stdout=out)
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess smoke
    raise SystemExit(main())
