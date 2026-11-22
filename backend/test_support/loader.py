"""Standalone loader for stdlib-only ``ttml_fixer`` service modules.

``ttml_fixer/__init__.py`` imports the FastAPI application, which pulls in
torch and the whole model stack.  Several service modules — notably
``result_cache`` and ``lease`` — are deliberately stdlib-only and are the
targets of offline fault-injection tests.  Importing them through the
package would drag the model stack into a test that must prove it never
loads one.

:func:`load_service` loads such a module **directly from its file** under a
private module name, bypassing package ``__init__`` execution.  This is the
real source file (the same bytes production imports), just isolated from
the package side effects.  Each call returns a fresh module instance, so
tests never leak state into each other.

Only use this for modules that do not use package-relative imports (check
first).  ``result_cache`` and ``lease`` qualify; anything importing
``..constants`` or torch does not — those belong to tests that exercise the
full application.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

__all__ = ["load_service", "services_dir"]


def services_dir() -> Path:
    """Path of ``backend/src/ttml_fixer/services`` on this checkout."""
    return Path(__file__).resolve().parent.parent / "src" / "ttml_fixer" / "services"


def load_service(name: str) -> ModuleType:
    """Load ``backend/src/ttml_fixer/services/<name>.py`` in isolation.

    Returns a fresh module object each call.  The module is registered in
    ``sys.modules`` under a unique private name (so dataclasses and pickle
    behave); repeated calls never share state.  The private registrations
    are harmless: nothing else imports those names.

    Raises:
        FileNotFoundError: If the service module does not exist.
    """
    path = services_dir() / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"no service module at {path}")
    module_name = f"_ttml_fixer_test_standalone_{name}_{id(path):x}_{_counter()}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot build import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


_counter_state = 0


def _counter() -> int:
    global _counter_state
    _counter_state += 1
    return _counter_state
