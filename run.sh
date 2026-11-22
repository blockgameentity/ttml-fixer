#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

case "${1:-}" in
  backend)
    echo "Starting backend on http://localhost:8000 ..."
    cd "$SCRIPT_DIR/backend"
    exec uv run uvicorn ttml_fixer.main:app --host 127.0.0.1 --port 8000 --reload
    ;;
  *)
    echo "Usage: $0 backend"
    echo ""
    echo "  backend   Start the Python FastAPI backend (port 8000)"
    echo ""
    echo "The UI lives in the spicy-ttml-sync Spicetify extension, not a web app."
    exit 1
    ;;
esac
