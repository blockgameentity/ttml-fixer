"""The offline guard: fail the test on network, model imports, or weight loads.

Required tests must run from a clean checkout with no songs, no model
weights, and no external services.  This module turns that from a
convention into an assertion: wrap a test (or a whole test module's work)
in :func:`guard_offline` and any violation raises immediately:

* :class:`NetworkAccessViolation` — any attempt to create a TCP/UDP socket,
  resolve a name, or open a URL (stdlib ``socket`` and ``urllib`` paths).
  Local IPC through ``socket.socketpair`` stays allowed: it is how
  ``multiprocessing.Pipe`` connects a supervisor to its child, and it never
  reaches an external service.
* :class:`BlockedImport` — importing a model/ML stack module (torch,
  transformers, librosa, ...).  ``ttml_fixer`` source under test is
  stdlib-only in these tests; if a code path suddenly needs torch, the
  guard makes that visible instead of silently downloading weights.
* :class:`WeightLoadViolation` — calling known weight-loading entry points
  (``torch.load``, ``torch.hub.load_state_dict_from_url``,
  ``huggingface_hub.snapshot_download``, ...) if they are somehow already
  importable.

Usage as a context manager::

    with guard_offline():
        result_cache.put(key, result)

Or via the pytest fixtures (both names are provided; ``offline`` is the
short one)::

    def test_thing(offline):
        ...

The deliberate-violation regression tests in
``test_fixture_infra.py::test_deliberate_violation_*`` prove each guard
trips, so a passing suite is evidence the guard is armed.

The guard is best-effort at the Python level: it blocks the stdlib network
entry points and known import paths.  It cannot sandbox the OS, but any
*required* test route to the network or to weights goes through one of the
blocked entry points — that is what the violation tests assert.
"""

from __future__ import annotations

import builtins
import contextlib
import socket
import sys
import threading
import urllib.request
from collections.abc import Iterator
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

import pytest

__all__ = [
    "DEFAULT_BLOCKED_IMPORTS",
    "DEFAULT_WEIGHT_LOADERS",
    "BlockedImport",
    "NetworkAccessViolation",
    "WeightLoadViolation",
    "guard_offline",
    "offline",
    "offline_guard",
]


class NetworkAccessViolation(AssertionError):
    """Raised when test code attempts network access under the offline guard."""


class BlockedImport(ImportError):
    """Raised when test code imports a model/ML stack under the offline guard."""


class WeightLoadViolation(AssertionError):
    """Raised when test code calls a weight-loading entry point."""


#: Top-level module names whose import is treated as "loading a model
#: stack" inside guarded tests.  Importing any of these means a test is on
#: its way to weights or native DSP code it must not need.
DEFAULT_BLOCKED_IMPORTS = frozenset(
    {
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "huggingface_hub",
        "accelerate",
        "compressed_tensors",
        "qwen_asr",
        "librosa",
        "soundfile",
        "av",
        "xgboost",
    }
)

#: ``(module_name, attribute_path)`` pairs that load model weights when
#: called.  Patched to raise :class:`WeightLoadViolation` if the module is
#: already imported when the guard activates (normal guarded tests never
#: import them in the first place — see ``DEFAULT_BLOCKED_IMPORTS``).
DEFAULT_WEIGHT_LOADERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("torch", ("load",)),
    ("torch.hub", ("load_state_dict_from_url",)),
    ("torch.hub", ("load",)),
    ("huggingface_hub", ("snapshot_download",)),
    ("huggingface_hub", ("hf_hub_download",)),
)


# ---------------------------------------------------------------------------
# Network blocking
# ---------------------------------------------------------------------------


#: The real ``socket.socket`` captured before the guard patches it.
_REAL_SOCKET = socket.socket
#: The real ``socket.socketpair`` captured before the guard patches it.
_REAL_SOCKETPAIR = socket.socketpair
#: Marker for the one stdlib call allowed to construct a socket object.
_LOCAL_IPC = threading.local()


def _network_violation(*_args: Any, **_kwargs: Any) -> Any:
    raise NetworkAccessViolation(
        "network access attempted inside an offline-guarded test "
        "(tests must not contact external services)"
    )


def _socket_violation(*args: Any, **kwargs: Any) -> Any:
    """Block socket construction unless the caller is local IPC.

    ``multiprocessing.Pipe`` is local IPC, not network access, but it is
    implemented on top of ``socket.socketpair`` — and since Python 3.14
    ``socket.socketpair`` constructs its descriptors through the module-level
    ``socket`` name the guard replaces.  Without this exception the worker
    supervisor tests would report a false network attempt when they spawn a
    child.  The marker is thread-local and set only for the duration of a real
    ``socketpair`` call, so ordinary socket creation still fails.
    """
    if getattr(_LOCAL_IPC, "active", False):
        return _REAL_SOCKET(*args, **kwargs)
    return _network_violation()


def _socketpair_allowed(*args: Any, **kwargs: Any) -> Any:
    """Run the real ``socketpair`` with local IPC explicitly permitted."""
    previous = getattr(_LOCAL_IPC, "active", False)
    _LOCAL_IPC.active = True
    try:
        return _REAL_SOCKETPAIR(*args, **kwargs)
    finally:
        _LOCAL_IPC.active = previous


def _weight_violation(*_args: Any, **_kwargs: Any) -> Any:
    raise WeightLoadViolation(
        "weight loading attempted inside an offline-guarded test "
        "(tests must not load model weights)"
    )


class _ImportBlocker(MetaPathFinder):
    """Meta-path finder that forbids importing model-stack modules.

    Only consulted for modules not yet in ``sys.modules``; the
    ``builtins.__import__`` wrapper in :func:`guard_offline` covers re-imports
    of modules another test already loaded.
    """

    def __init__(self, blocked: frozenset[str]) -> None:
        self.blocked = blocked

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        root = fullname.split(".", 1)[0]
        if root in self.blocked and fullname not in sys.modules:
            raise BlockedImport(
                f"importing {fullname!r} inside an offline-guarded test is "
                "blocked (tests must not load model stacks or weights)"
            )
        return None


@contextlib.contextmanager
def guard_offline(
    *,
    block_network: bool = True,
    block_imports: frozenset[str] | None = DEFAULT_BLOCKED_IMPORTS,
    block_weight_loaders: bool = True,
) -> Iterator[None]:
    """Fail loudly on network access, model-stack imports, or weight loads.

    Args:
        block_network: Replace stdlib socket/urllib entry points with
            raisers (:class:`NetworkAccessViolation`).
        block_imports: Top-level module names to forbid importing
            (:class:`BlockedImport`).  ``None`` disables import blocking.
        block_weight_loaders: Patch known weight-loading entry points on
            already-imported modules to raise
            :class:`WeightLoadViolation`.
    """
    patched: list[tuple[Any, str, Any]] = []
    finder: _ImportBlocker | None = None

    def _patch(obj: Any, name: str, value: Any) -> None:
        try:
            original = getattr(obj, name)
        except AttributeError:
            return  # nothing to neutralise on this object
        patched.append((obj, name, original))
        setattr(obj, name, value)

    real_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if block_imports and level == 0:
            root = name.split(".", 1)[0]
            if root in block_imports:
                raise BlockedImport(
                    f"importing {name!r} inside an offline-guarded test is "
                    "blocked (tests must not load model stacks or weights)"
                )
        return real_import(name, globals, locals, fromlist, level)

    try:
        if block_network:
            _patch(socket, "socket", _socket_violation)
            _patch(socket, "socketpair", _socketpair_allowed)
            _patch(socket, "create_connection", _network_violation)
            _patch(socket, "getaddrinfo", _network_violation)
            _patch(urllib.request, "urlopen", _network_violation)

        if block_weight_loaders:
            for module_name, attr_path in DEFAULT_WEIGHT_LOADERS:
                module = sys.modules.get(module_name)
                if module is None:
                    continue
                target: Any = module
                try:
                    for part in attr_path[:-1]:
                        target = getattr(target, part)
                except AttributeError:
                    continue
                _patch(target, attr_path[-1], _weight_violation)

        finder = None
        if block_imports:
            finder = _ImportBlocker(block_imports)
            sys.meta_path.insert(0, finder)
            _patch(builtins, "__import__", _guarded_import)

        yield
    finally:
        if finder is not None:
            with contextlib.suppress(ValueError):
                sys.meta_path.remove(finder)
        for obj, name, original in reversed(patched):
            setattr(obj, name, original)


# ---------------------------------------------------------------------------
# Pytest wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def offline_guard() -> Iterator[None]:
    """Pytest fixture: activate :func:`guard_offline` for one test."""
    with guard_offline():
        yield


@pytest.fixture
def offline() -> Iterator[None]:
    """Short alias for the :func:`offline_guard` fixture."""
    with guard_offline():
        yield
