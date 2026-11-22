"""Tiny fake worker for OS-process tests — run standalone via ``sys.executable``.

This script is intentionally dependency-free (stdlib only) and importable
only as a script: process tests spawn it with ``python fake_worker.py
<command> ...`` so crash / exit / restart behaviour is exercised with *real*
OS processes, cross-platform (no POSIX-only signals, no fork).

Commands
--------
``ok``
    Print a JSON line ``{"status": "ok", ...}`` and exit 0.
``fail``
    Print a JSON line ``{"status": "error", ...}`` to stderr and exit 3.
``crash``
    Raise an unhandled exception (traceback, exit code 1) — simulates a
    worker dying unexpectedly.
``exit <code>``
    Exit with the given code without output — simulates silent death.
``sleep <seconds>``
    Sleep, then exit 0 — simulates long-running work (the harness kills it
    to test forced termination).
``work <result-file> [--fail-file F]``
    Do one bounded unit of "work": write ``done`` to ``result-file``.  If
    ``--fail-file`` exists afterwards, exit 4 without writing — a
    deterministic crash-then-restart scenario for durability tests
    (attempt 1 leaves the fail marker and dies; attempt 2 sees no marker
    and completes).
``store-put --services-dir D --cache-dir C --key K --ttml X
[--crash-after-temp]``
    Load the real ``result_cache.py`` (standalone, stdlib-only) and write a
    completed entry.  With ``--crash-after-temp`` the worker writes the
    temp file exactly like ``put()`` does and then hard-exits (``os._exit``)
    *before* the atomic replace — simulating a killed worker mid-write, so
    tests can prove an interrupted attempt cannot publish a partial result.
``store-get --services-dir D --cache-dir C --key K``
    Load the real ``result_cache.py`` and print the cached entry as JSON.

All output is line-buffered JSON so the harness can parse it.  Every
command prints its own PID, which lets tests prove a "restarted" worker is
a genuinely new OS process.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def _emit(stream, payload: dict) -> None:
    stream.write(json.dumps(payload) + "\n")
    stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fake_worker")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ok")
    sub.add_parser("fail")
    sub.add_parser("crash")

    p_exit = sub.add_parser("exit")
    p_exit.add_argument("code", type=int)

    p_sleep = sub.add_parser("sleep")
    p_sleep.add_argument("seconds", type=float)

    p_work = sub.add_parser("work")
    p_work.add_argument("result_file")
    p_work.add_argument("--fail-file", default=None)

    p_sput = sub.add_parser("store-put")
    p_sput.add_argument("--services-dir", required=True)
    p_sput.add_argument("--cache-dir", required=True)
    p_sput.add_argument("--key", required=True)
    p_sput.add_argument("--ttml", required=True)
    p_sput.add_argument("--crash-after-temp", action="store_true")

    p_sget = sub.add_parser("store-get")
    p_sget.add_argument("--services-dir", required=True)
    p_sget.add_argument("--cache-dir", required=True)
    p_sget.add_argument("--key", required=True)

    args = parser.parse_args(argv)
    pid = os.getpid()

    if args.command == "ok":
        _emit(sys.stdout, {"status": "ok", "pid": pid})
        return 0

    if args.command == "fail":
        _emit(sys.stderr, {"status": "error", "pid": pid, "reason": "requested failure"})
        return 3

    if args.command == "crash":
        raise RuntimeError("fake worker crashed on purpose")

    if args.command == "exit":
        return args.code

    if args.command == "sleep":
        time.sleep(args.seconds)
        _emit(sys.stdout, {"status": "ok", "pid": pid, "slept": args.seconds})
        return 0

    if args.command == "work":
        if args.fail_file and os.path.exists(args.fail_file):
            _emit(
                sys.stderr,
                {"status": "error", "pid": pid, "reason": "fail marker present"},
            )
            return 4
        try:
            with open(args.result_file, "w", encoding="utf-8") as handle:
                handle.write("done")
        except OSError as exc:
            _emit(
                sys.stderr,
                {"status": "error", "pid": pid, "reason": f"write failed: {exc}"},
            )
            return 5
        _emit(sys.stdout, {"status": "ok", "pid": pid, "result_file": args.result_file})
        return 0

    if args.command == "store-put":
        rc = _load_result_cache(args.services_dir)
        os.environ["TTML_FIXER_RESULT_CACHE"] = "true"
        os.environ["TTML_FIXER_RESULT_CACHE_DIR"] = args.cache_dir
        result = {"status": "completed", "ttml_content": args.ttml}
        if args.crash_after_temp:
            # Replicate put() up to the point just before the atomic replace,
            # then die hard: a killed worker must leave no published entry.
            directory = Path(args.cache_dir)
            directory.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema": rc._SCHEMA,
                "key": args.key,
                "status": "completed",
                "created_at": time.time(),
                "result": result,
            }
            fd, temp_name = tempfile.mkstemp(
                prefix=".result-", suffix=".tmp", dir=str(directory)
            )
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            _emit(
                sys.stdout,
                {"status": "crashing", "pid": pid, "temp_name": temp_name},
            )
            os._exit(9)
        rc.put(args.key, result)
        _emit(
            sys.stdout,
            {"status": "ok", "pid": pid, "key": args.key, "stored": True},
        )
        return 0

    if args.command == "store-get":
        rc = _load_result_cache(args.services_dir)
        os.environ["TTML_FIXER_RESULT_CACHE"] = "true"
        os.environ["TTML_FIXER_RESULT_CACHE_DIR"] = args.cache_dir
        found = rc.get(args.key)
        _emit(
            sys.stdout,
            {"status": "ok", "pid": pid, "found": found is not None, "result": found},
        )
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 2


def _load_result_cache(services_dir: str):
    """Load the real ``result_cache.py`` standalone (no package import)."""
    path = Path(services_dir) / "result_cache.py"
    spec = importlib.util.spec_from_file_location(f"_rc_{os.getpid()}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    sys.exit(main())
