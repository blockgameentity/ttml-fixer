"""TTML Fixer package initialization.

The application reads several environment variables while importing
``constants``.  Load the backend-local ``.env`` here so those import-time
values are available whenever the package is imported (uvicorn, CLI tools).
Set ``TTML_FIXER_LOAD_DOTENV=0`` to skip the file entirely: tests, CI, and
read-only tooling then resolve configuration from the process environment
alone instead of whatever ``.env`` happens to sit beside the checkout.

The FastAPI application is exported **lazily** (PEP 562): importing the
package itself must stay torch-free so maintenance entry points such as
``python -m ttml_fixer.admin`` and ``python -m ttml_fixer.config`` can run
without loading a model stack.  Both legacy access styles keep working:

* ``from ttml_fixer import app``
* ``uvicorn ttml_fixer.main:app`` / ``from ttml_fixer.main import app``
"""

import os
from typing import Any

from dotenv import load_dotenv

#: Values that disable ``.env`` loading.  Anything else (including unset)
#: keeps the historical behavior so existing deployments need no change.
_DOTENV_DISABLED = frozenset({"0", "false", "no", "off"})


def _load_backend_dotenv() -> None:
    """Load the backend-local ``.env`` unless hermetic mode is requested."""
    requested = os.environ.get("TTML_FIXER_LOAD_DOTENV", "").strip().casefold()
    if requested in _DOTENV_DISABLED:
        return
    load_dotenv()


_load_backend_dotenv()

__all__ = ["app"]


def __getattr__(name: str) -> Any:
    """Lazily expose ``app`` without importing the model stack at import time."""
    if name == "app":
        from .main import app

        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"app"})
