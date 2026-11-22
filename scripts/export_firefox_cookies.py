#!/usr/bin/env python3
"""Export Firefox cookies through yt-dlp without requesting a YouTube URL."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--container", default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        from yt_dlp import YoutubeDL
    except ImportError:
        print("yt-dlp is not installed in the selected Python environment", file=sys.stderr)
        return 1

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    temporary.unlink(missing_ok=True)
    os.umask(0o077)

    browser_specification = ("firefox", args.profile, None, args.container)
    options = {
        "cookiesfrombrowser": browser_specification,
        "cookiefile": str(temporary),
        "quiet": True,
        "no_warnings": True,
    }
    try:
        # Accessing cookiejar forces browser extraction. YoutubeDL.close() then
        # writes it to cookiefile, without scraping a homepage or video URL.
        with YoutubeDL(options) as ydl:
            ydl.cookiejar
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("yt-dlp produced an empty cookie export")
        temporary.replace(output)
        output.chmod(0o600)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        print(f"Firefox cookie extraction failed: {exc}", file=sys.stderr)
        return 1

    print(f"Cookie export complete: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
