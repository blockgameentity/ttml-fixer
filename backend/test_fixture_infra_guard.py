"""Self-tests for the ``test_support`` offline guard (roadmap R1.2).

Each ``test_deliberate_violation_*`` test performs a **real** violation
inside the guard and asserts the guard fires.  A green run of this file is
therefore evidence the no-network / no-weights guard is armed, not merely
present.  These tests deliberately do *not* run under a module-level guard
fixture: each test activates (and inspects) the guard explicitly, and the
restore test must observe the true unguarded state.
"""

from __future__ import annotations

import builtins
import importlib
import socket
import sys
import urllib.request

import pytest

from test_support import guard as guard_mod

# ---------------------------------------------------------------------------
# Deliberate violations — the guard must fail each one
# ---------------------------------------------------------------------------


def test_deliberate_violation_network_socket_blocked() -> None:
    with guard_mod.guard_offline():
        with pytest.raises(guard_mod.NetworkAccessViolation):
            socket.create_connection(("127.0.0.1", 9))
        with pytest.raises(guard_mod.NetworkAccessViolation):
            socket.socket()
        with pytest.raises(guard_mod.NetworkAccessViolation):
            socket.getaddrinfo("example.com", 80)
        with pytest.raises(guard_mod.NetworkAccessViolation):
            urllib.request.urlopen("http://example.invalid")


def test_deliberate_violation_model_import_blocked() -> None:
    # Re-import path: ``__import__`` fires even for modules another test
    # already cached (torch is imported by the full suite).
    with guard_mod.guard_offline():
        with pytest.raises(guard_mod.BlockedImport):
            builtins.__import__("torch")
        with pytest.raises(guard_mod.BlockedImport):
            builtins.__import__("transformers")

    # Fresh-import path: the meta-path blocker catches first-time imports.
    with (
        guard_mod.guard_offline(block_imports=frozenset({"fake_ml_stack_xyz"})),
        pytest.raises(guard_mod.BlockedImport),
    ):
        importlib.import_module("fake_ml_stack_xyz")


def test_deliberate_violation_weight_loading_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate a world where torch.hub is already importable with a
    # weight-loading entry point; the guard must neutralise it.
    class _FakeHub:
        def __init__(self) -> None:
            self.called = False

        def load_state_dict_from_url(self, *_a, **_k):
            self.called = True
            return {"weights": "leaked"}

    fake_hub = _FakeHub()
    monkeypatch.setitem(sys.modules, "torch.hub", fake_hub)

    with guard_mod.guard_offline(), pytest.raises(guard_mod.WeightLoadViolation):
        fake_hub.load_state_dict_from_url("https://example.invalid/w.pt")
    assert not fake_hub.called


def test_offline_guard_restores_state_after_exit() -> None:
    real_socket = socket.socket
    real_import = builtins.__import__
    with guard_mod.guard_offline():
        assert socket.socket is not real_socket
        assert builtins.__import__ is not real_import
    assert socket.socket is real_socket
    assert builtins.__import__ is real_import
    # Imports work normally again.
    assert importlib.import_module("json") is not None


def test_offline_fixture_alias_is_exposed(offline) -> None:  # noqa: F811
    # The ``offline`` fixture from conftest must be usable by name alone.
    with pytest.raises(guard_mod.NetworkAccessViolation):
        socket.create_connection(("127.0.0.1", 9))


def test_guard_allowlist_of_blocked_names_covers_model_stacks() -> None:
    # The blocked-import set must include every model stack the pipeline
    # could reach for; failing this means required tests could silently
    # load weights.
    for name in ("torch", "torchaudio", "transformers", "huggingface_hub"):
        assert name in guard_mod.DEFAULT_BLOCKED_IMPORTS
    assert guard_mod.DEFAULT_WEIGHT_LOADERS  # non-empty weight entry list
