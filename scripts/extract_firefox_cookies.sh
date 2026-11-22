#!/usr/bin/env bash
set -euo pipefail

# Export Firefox's YouTube cookies to a Netscape cookie file that the backend
# can read without needing Firefox on the server. Close Firefox before running
# this script so its cookie database is not locked.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_OUTPUT="$REPO_DIR/backend/youtube-cookies.txt"

usage() {
  cat <<'EOF'
Usage: scripts/extract_firefox_cookies.sh [output-file] [profile]

Export Firefox cookies for yt-dlp. The default output is:
  backend/youtube-cookies.txt

The optional profile can be a Firefox profile name or path. It can also be set
with FIREFOX_PROFILE. Set FIREFOX_CONTAINER when using a Firefox container.
The generated file contains authentication cookies and must be kept private.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

output="${1:-$DEFAULT_OUTPUT}"
profile="${2:-${FIREFOX_PROFILE:-}}"
container="${FIREFOX_CONTAINER:-}"

mkdir -p "$(dirname "$output")"

if [[ -x "$REPO_DIR/backend/.venv/bin/python" ]]; then
  python_cmd=("$REPO_DIR/backend/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
  python_cmd=(uv run --project "$REPO_DIR/backend" python)
elif command -v python3 >/dev/null 2>&1; then
  python_cmd=(python3)
else
  echo "Python was not found. Install it or run 'uv sync' in backend first." >&2
  exit 1
fi

echo "Exporting Firefox cookies to $output ..."
python_args=("$SCRIPT_DIR/export_firefox_cookies.py" --output "$output")
if [[ -n "$profile" ]]; then
  python_args+=(--profile "$profile")
fi
if [[ -n "$container" ]]; then
  python_args+=(--container "$container")
fi
"${python_cmd[@]}" "${python_args[@]}"
echo "Set TTML_FIXER_YTDLP_COOKIE_FILE=$output in backend/.env."
