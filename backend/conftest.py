"""Shared pytest wiring for the backend suite.

Hermetic by construction: the single environment mutation below forces
``TTML_FIXER_LOAD_DOTENV=0`` so the suite never inherits a developer's local
``backend/.env``.  A pinned ``TTML_FIXER_MODEL_DEVICE=cuda`` there used to make
profile-resolution tests machine-dependent.  Subprocess-based tests copy
``os.environ``, so child processes stay hermetic too.

Beyond that flag it performs no environment mutation, no collection-time
imports of the application, and no autouse fixtures — existing tests (which
legitimately spin localhost servers) are unaffected unless they request a
fixture.

Fixtures exposed (from ``test_support.guard``):

``offline`` / ``offline_guard``
    Fail the test on network access, model-stack imports, or weight loads.
"""

import os

# Must be set before anything imports ``ttml_fixer``: the package loads ``.env``
# at import time unless this flag is off (see ``ttml_fixer/__init__.py``).
os.environ["TTML_FIXER_LOAD_DOTENV"] = "0"

from test_support.guard import offline, offline_guard  # noqa: E402,F401
