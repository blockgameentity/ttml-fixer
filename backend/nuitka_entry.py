"""Compiled backend launcher for optional Nuitka builds.

This module intentionally does not replace the normal ``uvicorn`` workflow. It
is a small, stable entrypoint that starts the same FastAPI application without
reload or worker supervision, which keeps the compiled artifact predictable.
"""

from __future__ import annotations

import argparse
import os

import uvicorn

from ttml_fixer.main import app


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the compiled TTML Fixer backend")
    parser.add_argument("--host", default=os.getenv("TTML_FIXER_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("TTML_FIXER_PORT", "8000")),
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    uvicorn.run(app, host=args.host, port=args.port, reload=False, workers=1)


if __name__ == "__main__":
    main()
