"""Subprocess harness: spawn real OS processes running ``fake_worker.py``.

Process-level behaviour (crash, exit codes, forced kill, restart with a new
PID) can only be exercised with real processes.  This harness spawns
``fake_worker.py`` via ``sys.executable`` so it works on Windows and POSIX
alike — no fork, no POSIX signals; termination uses :meth:`subprocess.Popen.kill`.

Everything is bounded: every wait has a timeout and a dead worker can never
hang the suite.  PID capture makes "the restarted worker is a new OS
process" an assertion instead of a hope.

Typical use::

    from test_support import process

    run = process.run_worker("ok", timeout=10)
    assert run.returncode == 0
    assert run.pid > 0

    handle = process.WorkerHandle("sleep", "30").spawn()
    handle.kill()
    assert handle.wait(timeout=10).returncode != 0
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "WorkerHandle",
    "WorkerResult",
    "run_worker",
    "wait_for_path",
    "worker_script",
]

#: Seconds to wait for a child to die after ``kill()`` before giving up.
KILL_TIMEOUT = 15.0

#: Poll interval for :func:`wait_for_path`.
POLL_INTERVAL = 0.01


def worker_script() -> Path:
    """Absolute path of the bundled ``fake_worker.py``."""
    return Path(__file__).resolve().parent / "fake_worker.py"


@dataclass(frozen=True)
class WorkerResult:
    """Outcome of one finished fake-worker process.

    Attributes:
        argv: The worker argv (including the interpreter).
        pid: OS process id (captured at spawn; ``None`` if spawn failed).
        returncode: Process exit code (``None`` if still running/unknown).
        stdout: Captured standard output.
        stderr: Captured standard error.
        duration: Wall seconds from spawn to exit (fake tests may assert on
            it loosely — never on exact values).
    """

    argv: tuple[str, ...]
    pid: int | None
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    duration: float = 0.0

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def json_lines(self, stream: str = "stdout") -> list[dict]:
        """Parse the worker's line-buffered JSON output.

        Unparseable lines are skipped, so partial output from a crashed
        worker still yields whatever was flushed before the crash.
        """
        text = self.stdout if stream == "stdout" else self.stderr
        out: list[dict] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                out.append(parsed)
        return out


class WorkerHandle:
    """A spawned (or spawnable) fake-worker process.

    Args:
        command: Fake-worker subcommand plus its arguments
            (e.g. ``("work", str(result_file))``).
        timeout: Default timeout for :meth:`wait`.
        env: Extra environment variables merged over a minimal base env.
    """

    def __init__(
        self,
        *command: str,
        timeout: float = 30.0,
        env: dict[str, str] | None = None,
    ) -> None:
        self.command = tuple(command)
        self.timeout = timeout
        self.extra_env = dict(env or {})
        self._proc: subprocess.Popen[str] | None = None
        self._started_at: float | None = None

    @property
    def argv(self) -> tuple[str, ...]:
        return (sys.executable, str(worker_script()), *self.command)

    def spawn(self) -> WorkerHandle:
        """Start the worker process and return ``self`` for chaining."""
        if self._proc is not None:
            raise RuntimeError("worker already spawned")
        env = {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            **self.extra_env,
        }
        self._started_at = time.monotonic()
        self._proc = subprocess.Popen(
            self.argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        return self

    def wait(self, timeout: float | None = None) -> WorkerResult:
        """Wait for the process to finish and collect its result.

        Raises:
            subprocess.TimeoutExpired: If the process outlives ``timeout``.
        """
        proc = self._require_proc()
        timeout = self.timeout if timeout is None else timeout
        stdout, stderr = proc.communicate(timeout=timeout)
        duration = (time.monotonic() - self._started_at) if self._started_at else 0.0
        return WorkerResult(
            argv=self.argv,
            pid=proc.pid,
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            duration=duration,
        )

    def kill(self) -> None:
        """Force-kill the process (no-op if it never spawned or already exited)."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        proc.kill()

    def wait_killed(self, timeout: float | None = None) -> WorkerResult:
        """Kill (if needed), then reap the process and return its result."""
        self.kill()
        return self.wait(timeout=timeout if timeout is not None else KILL_TIMEOUT)

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _require_proc(self) -> subprocess.Popen[str]:
        if self._proc is None:
            raise RuntimeError("worker not spawned yet — call spawn() first")
        return self._proc


def run_worker(
    *command: str,
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> WorkerResult:
    """Spawn a fake worker for ``command`` and wait for its result."""
    handle = WorkerHandle(*command, timeout=timeout, env=env)
    handle.spawn()
    return handle.wait()


def wait_for_path(
    path: Path | str,
    timeout: float = 10.0,
    *,
    poll: float = POLL_INTERVAL,
) -> bool:
    """Poll until ``path`` exists; ``False`` on timeout.

    Bounded and deterministic-friendly: used to await side effects of other
    processes without sleeping a guessed duration.
    """
    path = Path(path)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(poll)
    return path.exists()
