"""Scriptable fake pipeline stages: ASR, aligner, separator, downloader, model loader.

Every fake is cheap (no audio, no weights, no network), deterministic, and
fully scriptable per test:

* **Controlled outputs** — queue return values in order, or set a default.
* **Failure modes** — queue exceptions (``return-this-then-raise``), or make
  a call raise only for specific arguments.
* **Blocking events** — an outcome can block on a :class:`threading.Event`
  until the test releases it (``block-until-event``).
* **Call counters / recorded args** — every call is recorded as a
  :class:`Call` with its operation ID and arguments.
* **Operation IDs** — each call gets a deterministic, monotonically
  increasing ID (``"<fake-name>.<n>"``) so tests can correlate events across
  threads and processes without timestamps.
Typical use::

    from test_support import fakes

    asr = fakes.FakeASR()
    asr.enqueue(fakes.returns({"words": ["hello", "world"]}),
                fakes.raises(RuntimeError("model gone")))
    assert asr.transcribe(b"...")["words"] == ["hello", "world"]
    with pytest.raises(RuntimeError):
        asr.transcribe(b"...")
    assert asr.call_count == 2

Scripting API
-------------
``fake.enqueue(outcome, ...)`` queues per-call outcomes consumed in FIFO
order.  ``fake.set_default(...)`` sets what happens once the queue is empty
(default: the fake's own synthetic happy-path output).  ``fake.set_for(...)``
overrides behaviour for calls whose keyword arguments match, e.g. only the
call with ``audio=b"broken"`` raises.

Outcome constructors: :func:`returns`, :func:`raises`, :func:`blocks_until`
(block on a ``threading.Event``, then follow with another outcome), and
:func:`calls_back` (run an arbitrary function with the call
arguments and use its result).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "Block",
    "Call",
    "FakeAligner",
    "FakeASR",
    "FakeDownloader",
    "FakeModelHandle",
    "FakeModelLoader",
    "FakeSeparator",
    "FakeTimeout",
    "Invoke",
    "Outcome",
    "Raise",
    "Return",
    "ScriptedFake",
    "blocks_until",
    "calls_back",
    "raises",
    "returns",
]


class FakeTimeout(RuntimeError):
    """Raised when a blocking outcome waits longer than its timeout."""


@dataclass(frozen=True)
class Call:
    """One recorded invocation of a fake's method.

    Attributes:
        op_id: Deterministic operation ID, ``"<fake-name>.<n>"``.
        method: Name of the called method.
        args: Positional arguments.
        kwargs: Keyword arguments.
    """

    op_id: str
    method: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


# ---------------------------------------------------------------------------
# Script outcomes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """Base class for scripted call outcomes."""


@dataclass(frozen=True)
class Return(Outcome):
    """Return ``value`` from the call."""

    value: Any = None


@dataclass(frozen=True)
class Raise(Outcome):
    """Raise ``exception`` from the call."""

    exception: BaseException


@dataclass(frozen=True)
class Invoke(Outcome):
    """Call ``fn(*args, **kwargs)`` and return its result."""

    fn: Callable[..., Any]


@dataclass(frozen=True)
class Block(Outcome):
    """Block on ``event`` (or ``event.wait(timeout)``) before applying ``then``.

    ``then`` is the outcome to apply once the event fires (default: return
    ``None``).  If the event does not fire within ``timeout`` seconds a
    :class:`FakeTimeout` is raised, so a deadlocked test fails fast instead
    of hanging the suite.
    """

    event: threading.Event
    then: Outcome | None = None
    timeout: float = 30.0


def returns(value: Any = None) -> Return:
    """Outcome: return ``value``."""
    return Return(value)


def raises(exception: BaseException) -> Raise:
    """Outcome: raise ``exception``."""
    return Raise(exception)


def blocks_until(
    event: threading.Event,
    then: Outcome | None = None,
    *,
    timeout: float = 30.0,
) -> Block:
    """Outcome: block on ``event``, then apply ``then`` (default: return ``None``)."""
    return Block(event=event, then=then, timeout=timeout)


def calls_back(fn: Callable[..., Any]) -> Invoke:
    """Outcome: call ``fn`` with the call's arguments and return its result."""
    return Invoke(fn)


# ---------------------------------------------------------------------------
# Scriptable base
# ---------------------------------------------------------------------------


@dataclass
class _Script:
    queue: list[Outcome] = field(default_factory=list)
    default: Outcome | None = None
    arg_matchers: list[tuple[Mapping[str, Any], Outcome]] = field(default_factory=list)


class ScriptedFake:
    """Base class implementing scripting, call recording, and counters.

    Subclasses define their real methods and route each through
    :meth:`_dispatch`, which resolves the scripted outcome and records the
    call.  All bookkeeping is thread-safe.
    """

    #: Human-readable fake name; prefixes every operation ID.
    fake_name: str = "fake"

    def __init__(self, default: Outcome | None = None) -> None:
        self._lock = threading.Lock()
        self._script = _Script(default=default)
        self._calls: list[Call] = []
        self._counter = 0

    # -- scripting ---------------------------------------------------------

    def enqueue(self, *outcomes: Outcome) -> None:
        """Queue outcomes consumed one per call, in FIFO order."""
        with self._lock:
            self._script.queue.extend(outcomes)

    def set_default(self, outcome: Outcome | None) -> None:
        """Set the outcome used once the script queue is empty.

        ``None`` restores the subclass's built-in synthetic happy path.
        """
        with self._lock:
            self._script.default = outcome

    def set_for(self, match: Mapping[str, Any], outcome: Outcome) -> None:
        """Override the outcome for calls whose kwargs are a superset of ``match``.

        Argument-matched outcomes take priority over the queue and default,
        which makes "every call except the broken one succeeds" trivial::

            fake.set_for({"audio": b"broken"}, raises(RuntimeError("bad input")))
        """
        with self._lock:
            self._script.arg_matchers.append((dict(match), outcome))

    # -- introspection -----------------------------------------------------

    @property
    def calls(self) -> list[Call]:
        """All recorded calls in order."""
        with self._lock:
            return list(self._calls)

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self._calls)

    def calls_to(self, method: str) -> list[Call]:
        """Recorded calls for one method, in order."""
        return [c for c in self.calls if c.method == method]

    def last_call(self) -> Call | None:
        with self._lock:
            return self._calls[-1] if self._calls else None

    def _current_op_id(self) -> str:
        """Operation ID of the call currently being dispatched."""
        call = self.last_call()
        if call is None:
            raise RuntimeError("no call recorded yet")
        return call.op_id

    def reset(self) -> None:
        """Clear the script and all recorded calls (counters restart at 1)."""
        with self._lock:
            self._script = _Script(default=self._script.default)
            self._calls.clear()
            self._counter = 0

    # -- dispatch ----------------------------------------------------------

    def _dispatch(
        self,
        method: str,
        *args: Any,
        default: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Record the call, resolve its outcome, and apply it.

        Args:
            method: Method name used for recording and scripting.
            default: Synthetic happy-path producer used when no outcome is
                scripted and no default was set.
        """
        with self._lock:
            self._counter += 1
            call = Call(
                op_id=f"{self.fake_name}.{self._counter}",
                method=method,
                args=args,
                kwargs=dict(kwargs),
            )
            self._calls.append(call)
            outcome = self._resolve_locked(kwargs)
        return _apply_outcome(outcome, call, default)

    def _resolve_locked(self, kwargs: Mapping[str, Any]) -> Outcome | None:
        for match, outcome in self._script.arg_matchers:
            if all(kwargs.get(k) == v for k, v in match.items()):
                return outcome
        if self._script.queue:
            return self._script.queue.pop(0)
        return self._script.default


def _apply_outcome(
    outcome: Outcome | None,
    call: Call,
    default: Callable[..., Any] | None,
) -> Any:
    while True:
        if outcome is None:
            return default(*call.args, **call.kwargs) if default is not None else None
        if isinstance(outcome, Return):
            return outcome.value
        if isinstance(outcome, Raise):
            raise outcome.exception
        if isinstance(outcome, Invoke):
            return outcome.fn(*call.args, **call.kwargs)
        if isinstance(outcome, Block):
            if not outcome.event.wait(outcome.timeout):
                raise FakeTimeout(
                    f"{call.op_id}: blocked outcome timed out after {outcome.timeout}s"
                )
            outcome = outcome.then
            continue
        raise TypeError(f"unsupported scripted outcome: {outcome!r}")


# ---------------------------------------------------------------------------
# Concrete fakes
# ---------------------------------------------------------------------------


class FakeASR(ScriptedFake):
    """Fake automatic speech recognizer.

    ``transcribe(audio, sample_rate=16000)`` returns a synthetic result
    shaped like the transcriber's contract::

        {"text": ..., "words": [{"word", "start", "end"}, ...],
         "language": ..., "op_id": ...}

    ``segments`` fixes the synthetic output (word/start/end in **seconds**);
    the default is three evenly spaced words over 1.5 s.
    """

    fake_name = "asr"

    def __init__(
        self,
        segments: Sequence[Mapping[str, Any]] | None = None,
        *,
        language: str = "en",
    ) -> None:
        super().__init__()
        self.segments = (
            [dict(s) for s in segments]
            if segments is not None
            else [
                {"word": "hello", "start": 0.0, "end": 0.4},
                {"word": "brave", "start": 0.5, "end": 0.9},
                {"word": "world", "start": 1.0, "end": 1.5},
            ]
        )
        self.language = language

    def transcribe(
        self,
        audio: bytes,
        sample_rate: int = 16000,
        *,
        language: str | None = None,
    ) -> dict[str, Any]:
        result = self._dispatch(
            "transcribe",
            audio=audio,
            sample_rate=sample_rate,
            language=language,
            default=lambda **_k: {
                "text": " ".join(s["word"] for s in self.segments),
                "words": [dict(s) for s in self.segments],
                "language": language or self.language,
            },
        )
        if isinstance(result, dict):
            result.setdefault("op_id", self._current_op_id())
        return result


class FakeAligner(ScriptedFake):
    """Fake forced aligner.

    ``align(words, audio, sample_rate=16000)`` returns synthetic word
    timings: each word gets ``unit`` seconds (default 0.35) laid end to end,
    so expected timings are exact and deterministic.
    """

    fake_name = "aligner"

    def __init__(self, *, unit: float = 0.35) -> None:
        super().__init__()
        self.unit = unit

    def align(
        self,
        words: Sequence[str],
        audio: bytes,
        sample_rate: int = 16000,
        *,
        start_at: float = 0.0,
    ) -> dict[str, Any]:
        def _synthetic(**_k: Any) -> dict[str, Any]:
            timings = []
            cursor = start_at
            for word in words:
                timings.append(
                    {"word": word, "start": round(cursor, 3), "end": round(cursor + self.unit, 3)}
                )
                cursor += self.unit
            return {"words": timings, "op_id": self._current_op_id()}

        return self._dispatch(
            "align",
            words=list(words),
            audio=audio,
            sample_rate=sample_rate,
            start_at=start_at,
            default=_synthetic,
        )


class FakeSeparator(ScriptedFake):
    """Fake vocal separator.

    ``separate(audio, sample_rate=16000)`` returns the synthetic stems
    ``{"vocals": audio, "accompaniment": b""}`` — a passthrough — so tests
    can assert which buffer reached the aligner without real DSP.
    """

    fake_name = "separator"

    def separate(
        self, audio: bytes, sample_rate: int = 16000
    ) -> dict[str, bytes]:
        return self._dispatch(
            "separate",
            audio=audio,
            sample_rate=sample_rate,
            default=lambda audio=b"", **_k: {"vocals": audio, "accompaniment": b""},
        )


class FakeDownloader(ScriptedFake):
    """Fake media/weight downloader — records URLs, touches no network.

    ``download(url, dest=None)`` returns synthetic bytes
    ``b"fake-download:" + url`` (or writes them to ``dest`` and returns the
    path).  All requested URLs are recorded in :attr:`requested_urls`, so a
    test can assert *nothing* asked for the network by asserting the list is
    empty — or that only expected fake URLs were requested.
    """

    fake_name = "downloader"

    def __init__(self) -> None:
        super().__init__()
        self.requested_urls: list[str] = []

    def download(self, url: str, dest: str | None = None) -> Any:
        def _synthetic(url: str = "", dest: str | None = None, **_k: Any) -> Any:
            self.requested_urls.append(url)
            payload = b"fake-download:" + url.encode()
            if dest is not None:
                try:
                    Path(dest).write_bytes(payload)
                except OSError as exc:
                    raise RuntimeError(f"fake downloader could not write {dest!r}") from exc
                return dest
            return payload

        return self._dispatch("download", url=url, dest=dest, default=_synthetic)


@dataclass(frozen=True)
class FakeModelHandle:
    """Opaque handle returned by :meth:`FakeModelLoader.load`."""

    name: str
    op_id: str
    resident: bool = True


class FakeModelLoader(ScriptedFake):
    """Fake model loader with residency tracking and load/unload counters.

    Mirrors the real services' ``load()`` / ``unload()`` protocol without
    touching weights.  ``load(name)`` returns a :class:`FakeModelHandle`;
    ``unload(name)`` flips residency.  Counters make "loaded exactly once"
    and "never loaded at all" assertions trivial — the latter is the
    no-weights proof for API-layer tests.
    """

    fake_name = "model_loader"

    def __init__(self) -> None:
        super().__init__()
        self._resident: dict[str, FakeModelHandle] = {}
        self.load_count = 0
        self.unload_count = 0

    def load(self, name: str) -> FakeModelHandle:
        def _synthetic(name: str = "", **_k: Any) -> FakeModelHandle:
            self.load_count += 1
            handle = FakeModelHandle(name=name, op_id=self._current_op_id())
            self._resident[name] = handle
            return handle

        return self._dispatch("load", name=name, default=_synthetic)

    def unload(self, name: str) -> None:
        def _synthetic(name: str = "", **_k: Any) -> None:
            self.unload_count += 1
            self._resident.pop(name, None)

        self._dispatch("unload", name=name, default=_synthetic)

    def is_loaded(self, name: str) -> bool:
        return name in self._resident

    @property
    def resident(self) -> frozenset[str]:
        return frozenset(self._resident)

    @property
    def total_loads(self) -> int:
        return self.load_count

    @property
    def total_unloads(self) -> int:
        return self.unload_count
