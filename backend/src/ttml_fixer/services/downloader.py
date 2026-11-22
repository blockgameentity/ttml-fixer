"""Acquire audio by searching YouTube Music with the yt-dlp Python API.

Spotify's DRM prevents the Spicetify extension from reading track audio directly.
The client therefore sends the current track metadata to the backend. This
module searches YouTube Music with that metadata, downloads the selected result,
and verifies its duration before the alignment pipeline sees any bytes.

yt-dlp runs in bounded worker threads so parallel searches and downloads remain
compatible with Windows uvicorn reload workers.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import difflib
import ipaddress
import json
import logging
import ntpath
import os
import re
import shutil
import socket
import tempfile
import threading
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TypeVar, cast

from ..constants import DOWNLOAD_ENABLED as ENABLED
from ..constants import (
    DURATION_TOLERANCE_ABS_S,
    DURATION_TOLERANCE_PCT,
    ENV_YTDLP_COOKIE_FILE,
    ENV_YTDLP_COOKIES_FROM_BROWSER,
    download_concurrency,
    env_str,
    ytdlp_search_concurrency,
)
from .media_tools import MediaToolsError, probe_duration

logger = logging.getLogger(__name__)

YTDLP_TIMEOUT_S = 20 * 60
YTDLP_SEARCH_TIMEOUT_S = 90
FFPROBE_TIMEOUT_S = 30
SEARCH_DURATION_MIN_RATIO = 0.5
# Search metadata is allowed to be stale, but a result substantially longer
# than the requested track is usually a playlist, mix, podcast, or long-form
# upload. Keep this guard strict enough to avoid downloading those files.
SEARCH_DURATION_MAX_RATIO = 1.5
SEARCH_DURATION_SLACK_S = 60.0
_YTDLP_BROWSER_NAMES = frozenset({
    "brave",
    "chrome",
    "chromium",
    "edge",
    "firefox",
    "opera",
    "safari",
    "vivaldi",
    "whale",
})
_YOUTUBE_BOT_CHALLENGE_MARKERS = (
    "sign in to confirm you’re not a bot",
    "sign in to confirm you're not a bot",
    "use --cookies-from-browser or --cookies",
)
_YOUTUBE_AUTH_COOKIE_NAMES = frozenset({
    "APISID",
    "HSID",
    "LOGIN_INFO",
    "SAPISID",
    "SID",
    "SSID",
    "__Secure-1PAPISID",
    "__Secure-1PSID",
    "__Secure-3PAPISID",
    "__Secure-3PSID",
})
_PLACEHOLDER_TITLE_MARKERS = (
    "insert title here",
    "insert song title here",
    "put title of song here",
    "title of song here",
    "song title here",
    "song name here",
    "track title here",
    "track name here",
    "title goes here",
)

_COMMAND_EXECUTOR_LOCK = threading.Lock()
_COMMAND_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None
_COMMAND_EXECUTOR_WORKERS: int | None = None
_SEARCH_EXECUTOR_LOCK = threading.Lock()
_SEARCH_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None
_SEARCH_EXECUTOR_WORKERS: int | None = None
_COOKIE_STAGE_LOCK = threading.Lock()
_STAGED_COOKIE_FILES: set[Path] = set()
_T = TypeVar("_T")


class DownloadError(Exception):
    """Raised when audio cannot be searched, downloaded, or verified."""


@dataclass(frozen=True)
class _SearchCandidate:
    url: str
    title: str
    artists: tuple[str, ...] = ()
    duration_ms: int | None = None
    album: str | None = None


@dataclass(frozen=True)
class _CandidateAttempt:
    index: int
    candidate: _SearchCandidate
    audio: Path | None = None
    duration_s: float | None = None
    error: str | None = None


def _command_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Return the bounded process-wide executor used by yt-dlp."""
    global _COMMAND_EXECUTOR, _COMMAND_EXECUTOR_WORKERS
    workers = download_concurrency()
    with _COMMAND_EXECUTOR_LOCK:
        if _COMMAND_EXECUTOR is None or _COMMAND_EXECUTOR_WORKERS != workers:
            old = _COMMAND_EXECUTOR
            _COMMAND_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="ytdlp",
            )
            _COMMAND_EXECUTOR_WORKERS = workers
            if old is not None:
                old.shutdown(wait=False, cancel_futures=True)
        return _COMMAND_EXECUTOR


def _search_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Return the process-wide executor dedicated to metadata searches."""
    global _SEARCH_EXECUTOR, _SEARCH_EXECUTOR_WORKERS
    workers = ytdlp_search_concurrency()
    with _SEARCH_EXECUTOR_LOCK:
        if _SEARCH_EXECUTOR is None or _SEARCH_EXECUTOR_WORKERS != workers:
            old = _SEARCH_EXECUTOR
            _SEARCH_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="ytdlp-search",
            )
            _SEARCH_EXECUTOR_WORKERS = workers
            if old is not None:
                old.shutdown(wait=False, cancel_futures=True)
        return _SEARCH_EXECUTOR


def _run_with_executor(
    executor: concurrent.futures.ThreadPoolExecutor,
    operation: Callable[..., _T],
    *args: Any,
    timeout: float,
    **kwargs: Any,
) -> _T:
    """Run one synchronous operation with a bounded executor and timeout."""
    future = executor.submit(operation, *args, **kwargs)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise DownloadError(
            f"media operation timed out after {timeout:.0f}s"
        ) from exc


def _run_bounded(
    operation: Callable[..., _T],
    *args: Any,
    timeout: float,
    **kwargs: Any,
) -> _T:
    """Run one synchronous library operation in the bounded executor."""
    return _run_with_executor(
        _command_executor(), operation, *args, timeout=timeout, **kwargs
    )


async def _run_bounded_async(
    operation: Callable[..., _T],
    *args: Any,
    timeout: float,
    **kwargs: Any,
) -> _T:
    """Await a bounded worker without using asyncio subprocess APIs."""
    return await asyncio.to_thread(
        _run_bounded,
        operation,
        *args,
        timeout=timeout,
        **kwargs,
    )


async def _run_search_bounded_async(
    operation: Callable[..., _T],
    *args: Any,
    timeout: float,
    **kwargs: Any,
) -> _T:
    """Await a metadata operation in the dedicated search worker pool."""
    return await asyncio.to_thread(
        _run_with_executor,
        _search_executor(),
        operation,
        *args,
        timeout=timeout,
        **kwargs,
    )


def _normalise(value: str | None) -> str:
    return " ".join((value or "").casefold().split())


def _search_title_key(value: str | None) -> str:
    """Normalise punctuation around titles returned by arbitrary uploaders."""
    return " ".join(re.findall(r"[a-z0-9]+", (value or "").casefold()))


def _search_title_variants(value: str | None) -> tuple[str, ...]:
    """Return the original title and safe separator-normalised search forms.

    YouTube search treats separators such as ``/`` inconsistently. Spotify
    titles containing them are common for mashups and medleys, so preserve the
    original form while also searching a whitespace-separated form. This only
    expands titles that actually contain a separator and does not change the
    existing query set for ordinary titles.
    """
    if not isinstance(value, str) or not value.strip():
        return ()
    original = " ".join(value.split())
    canonical = re.sub(r"\s*[/|\\]\s*", " ", original)
    canonical = " ".join(canonical.split())
    if canonical and canonical.casefold() != original.casefold():
        return original, canonical
    return (original,)


def _is_placeholder_title(value: str | None) -> bool:
    """Return whether a search result still contains a template placeholder."""
    title = _search_title_key(value)
    if not title:
        return False
    padded = f" {title} "
    return any(f" {marker} " in padded for marker in _PLACEHOLDER_TITLE_MARKERS)


def _placeholder_title_matches(candidate: str | None, expected: str | None) -> bool:
    """Return whether a placeholder-looking candidate exactly matches metadata.

    Some legitimate independent releases use titles such as ``Insert Song
    Title Here`` literally. Keep rejecting unsolicited template results, but
    allow an exact match when the requested track has the same title.
    """
    return bool(
        candidate
        and expected
        and _is_placeholder_title(expected)
        and _search_title_key(candidate) == _search_title_key(expected)
    )


def _title_for_identity(value: str | None) -> str | None:
    """Return a trustworthy expected title, omitting template placeholders."""
    if not value or _is_placeholder_title(value):
        return None
    return value


def _parse_browser_cookie_source(value: str) -> tuple[str, str | None, None, None]:
    """Parse the supported ``browser[:profile]`` cookie-source syntax."""
    browser, separator, profile = value.strip().partition(":")
    browser = browser.casefold()
    if browser not in _YTDLP_BROWSER_NAMES:
        supported = ", ".join(sorted(_YTDLP_BROWSER_NAMES))
        raise DownloadError(
            f"Invalid {ENV_YTDLP_COOKIES_FROM_BROWSER} browser {browser!r}; "
            f"expected one of: {supported}"
        )
    return browser, profile.strip() if separator and profile.strip() else None, None, None


def _is_youtube_bot_challenge(message: str | None) -> bool:
    """Return whether yt-dlp reported YouTube's account bot challenge."""
    normalised = (message or "").casefold()
    return any(marker in normalised for marker in _YOUTUBE_BOT_CHALLENGE_MARKERS)


def _youtube_auth_guidance() -> str:
    configured = _configured_ytdlp_cookie_file()
    if configured:
        cookie_file = Path(configured).expanduser()
        if cookie_file.is_file():
            if not _cookie_file_is_netscape(cookie_file):
                return (
                    "The configured cookie file is not in Netscape cookies.txt "
                    "format. Re-export cookies in Netscape format while signed in "
                    "at youtube.com, then restart the backend."
                )
            if not _cookie_file_has_youtube_auth(cookie_file):
                return (
                    "The configured cookie file is being passed to yt-dlp, but it "
                    "contains no YouTube-scoped account authentication cookies. "
                    "It only provides anonymous/visitor cookies, so it cannot satisfy "
                    "sign-in checks such as age-restricted videos. Re-export cookies "
                    "while signed in at youtube.com, then restart the backend."
                )
            return (
                "The configured cookie file is being passed to yt-dlp, but YouTube "
                "rejected its authentication. Re-export fresh cookies while signed "
                "in at youtube.com, then restart the backend."
            )
    return (
        "YouTube requires authentication. Set "
        f"{ENV_YTDLP_COOKIE_FILE} to an exported Netscape cookies.txt file, or "
        f"set {ENV_YTDLP_COOKIES_FROM_BROWSER}=firefox "
        "(optionally firefox:PROFILE) in backend/.env, then restart the backend. "
        "The cookie file is preferred."
    )


def _text_similarity(expected: str, actual: str) -> float:
    # Use the same punctuation-tolerant representation as identity matching so
    # a title such as ``Pictures/Collide`` scores like ``Pictures Collide``.
    expected_n = _search_title_key(expected) or _normalise(expected)
    actual_n = _search_title_key(actual) or _normalise(actual)
    if not expected_n or not actual_n:
        return 0.0
    expected_tokens = set(expected_n.split())
    actual_tokens = set(actual_n.split())
    overlap = len(expected_tokens & actual_tokens) / max(
        1, len(expected_tokens | actual_tokens)
    )
    sequence = difflib.SequenceMatcher(None, expected_n, actual_n).ratio()
    return max(overlap, sequence)


def _as_artists(entry: dict[str, Any]) -> tuple[str, ...]:
    raw = entry.get("artists")
    if isinstance(raw, list):
        values = [str(item.get("name", item)) if item else "" for item in raw]
    elif isinstance(raw, str):
        values = [raw]
    else:
        values = []
    for key in ("artist", "uploader", "channel"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip() and value not in values:
            values.append(value)
    return tuple(value.strip() for value in values if value and value.strip())


def _entry_duration_ms(entry: dict[str, Any]) -> int | None:
    value = entry.get("duration")
    if isinstance(value, (int, float)) and value > 0:
        return round(float(value) * 1000)
    return None


def _is_playlist_url(value: str | None) -> bool:
    """Return whether a YouTube URL addresses a playlist rather than a video."""
    if not isinstance(value, str) or not value:
        return False
    parsed = urllib.parse.urlsplit(value)
    path = parsed.path.casefold().rstrip("/")
    query = urllib.parse.parse_qs(parsed.query)
    if path.endswith("/playlist"):
        return True
    # A watch URL with both ``v`` and ``list`` is still an individual video.
    return "list" in query and "v" not in query


def _is_playlist_entry(entry: dict[str, Any]) -> bool:
    """Identify playlist results returned by yt-dlp's flat search extractor."""
    entry_type = str(entry.get("_type") or entry.get("type") or "").casefold()
    if entry_type in {"playlist", "multi_video", "compat_list"}:
        return True

    for key in ("webpage_url", "url"):
        if _is_playlist_url(entry.get(key)):
            return True

    # YouTube Music sometimes labels a playlist result this way while
    # returning a synthetic watch URL for the first item.
    title = entry.get("title")
    return isinstance(title, str) and _normalise(title).endswith("(playlist)")


def _is_supported_video_url(value: str | None) -> bool:
    """Allow only HTTPS video URLs on YouTube-controlled hostnames."""
    if not isinstance(value, str) or len(value) > 2048:
        return False
    try:
        parsed = urllib.parse.urlsplit(value)
        host = (parsed.hostname or "").casefold().rstrip(".")
        port = parsed.port
    except ValueError:
        return False
    youtube_host = (
        host == "youtu.be"
        or host == "youtube.com"
        or host.endswith(".youtube.com")
    )
    if not (
        parsed.scheme.casefold() == "https"
        and youtube_host
        and port in (None, 443)
        and parsed.username is None
        and parsed.password is None
        and not _is_playlist_url(value)
    ):
        return False
    path_parts = [part for part in parsed.path.casefold().split("/") if part]
    if host == "youtu.be":
        video_id = path_parts[0] if len(path_parts) == 1 else ""
    elif path_parts == ["watch"]:
        video_ids = urllib.parse.parse_qs(parsed.query).get("v", [])
        video_id = video_ids[0] if len(video_ids) == 1 else ""
    elif len(path_parts) == 2 and path_parts[0] in {"embed", "live", "shorts"}:
        video_id = path_parts[1]
    else:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", video_id))


def _resolve_public_host(
    host: str, *, resolver: Callable[..., Any] | None = None
) -> tuple[str, ...]:
    """Resolve a downloader host and reject loopback/private/reserved targets."""
    lookup = resolver or socket.getaddrinfo
    try:
        records = lookup(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise DownloadError("media host could not be safely resolved") from exc
    addresses: set[str] = set()
    for record in records:
        try:
            address = ipaddress.ip_address(record[4][0])
        except (ValueError, IndexError, TypeError) as exc:
            raise DownloadError("media host returned an invalid address") from exc
        if not address.is_global:
            raise DownloadError("media host resolved to a non-public address")
        addresses.add(str(address))
    if not addresses:
        raise DownloadError("media host returned no addresses")
    return tuple(sorted(addresses))


def _entry_url(entry: dict[str, Any]) -> str | None:
    value = entry.get("webpage_url") or entry.get("url")
    if _is_playlist_url(value):
        return None
    if isinstance(value, str):
        # Keep the source URL intact for generic YouTube fallback results, but
        # never hand yt-dlp an arbitrary URL that could target private services.
        return value if _is_supported_video_url(value) else None
    entry_id = entry.get("id")
    if isinstance(entry_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", entry_id):
        return f"https://music.youtube.com/watch?v={entry_id}"
    return None


def _candidate_key(url: str) -> str:
    """Deduplicate the same YouTube video returned by different search hosts."""
    parsed = urllib.parse.urlsplit(url)
    host = parsed.netloc.casefold().removeprefix("www.")
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/", 1)[0]
        if video_id:
            return f"youtube:{video_id}"
    if host.endswith("youtube.com"):
        query = urllib.parse.parse_qs(parsed.query)
        video_id = query.get("v", [""])[0]
        if video_id:
            return f"youtube:{video_id}"
    return url


def _candidate_score(
    candidate: _SearchCandidate,
    *,
    title: str | None,
    artists: list[str],
    duration_ms: int | None,
    album: str | None,
) -> float:
    title = _title_for_identity(title)
    score = 0.0
    if title:
        score += 0.65 * _text_similarity(title, candidate.title)
    if artists and candidate.artists:
        expected = " ".join(artists)
        actual = " ".join(candidate.artists)
        pairwise = max(
            _text_similarity(expected_artist, candidate_artist)
            for expected_artist in artists
            for candidate_artist in candidate.artists
        )
        score += 0.25 * max(_text_similarity(expected, actual), pairwise)
    if duration_ms and candidate.duration_ms:
        delta = abs(duration_ms - candidate.duration_ms)
        score += 0.10 * max(0.0, 1.0 - delta / max(duration_ms, 1))
    elif album and candidate.album:
        score += 0.10 * _text_similarity(album, candidate.album)
    return score


def _build_search_query(
    query: str | None,
    *,
    title: str | None,
    artists: list[str],
    album: str | None,
) -> str:
    parts: list[str] = []
    title_value = _title_for_identity(title)
    for value in ([title_value] if title_value else []) + artists + ([album] if album else []):
        value = value.strip()
        if value and value not in parts:
            parts.append(value)
    if not parts and query and not _is_placeholder_title(query):
        parts.append(query.strip())
    return " ".join(parts)


def _build_search_queries(
    query: str | None,
    *,
    title: str | None,
    artists: list[str],
    album: str | None,
) -> list[str]:
    """Return metadata-first query variants, followed by broad fallbacks."""
    variants: list[str] = []

    def add(values: list[str]) -> None:
        value = " ".join(item.strip() for item in values if item and item.strip())
        if value and value not in variants:
            variants.append(value)

    title_variants = _search_title_variants(_title_for_identity(title))

    # Strong metadata queries must stay ahead of title-only fallbacks. Common
    # titles such as "Pro" otherwise return unrelated exact-title recordings
    # that score better than the intended independent track.
    for title_variant in title_variants:
        add([title_variant] + artists + ([album] if album else []))
    for title_variant in title_variants:
        add([title_variant] + artists)
    if title_variants and artists:
        for title_variant in title_variants:
            add([title_variant, artists[0]])
            add([artists[0], title_variant])
    if title_variants and album:
        for title_variant in title_variants:
            add([title_variant, album])
    for title_variant in title_variants:
        add([title_variant])
    if query and not _is_placeholder_title(query):
        add([query])
    return variants


def _configured_ytdlp_cookie_file() -> str:
    """Return the current cookie-file setting from the process environment."""
    return env_str(ENV_YTDLP_COOKIE_FILE, "").strip()


def _cookie_file_is_writable(cookie_file: Path) -> bool:
    """Return whether yt-dlp can open the cookie file for its cookie updates."""
    try:
        # yt-dlp may save cookie-jar updates when YoutubeDL closes. Opening in
        # append mode tests the relevant permission without changing contents.
        with cookie_file.open("a", encoding="utf-8"):
            pass
    except OSError:
        return False
    return True


def _cleanup_staged_cookie_files() -> None:
    """Remove writable cookie copies created for read-only cookie sources."""
    with _COOKIE_STAGE_LOCK:
        staged = list(_STAGED_COOKIE_FILES)
        _STAGED_COOKIE_FILES.clear()
    for cookie_file in staged:
        try:
            cookie_file.unlink()
        except OSError:
            pass


def _cleanup_staged_cookie_option(options: dict[str, Any]) -> None:
    """Remove the staged cookie file used by one yt-dlp operation."""
    value = options.get("cookiefile")
    if not isinstance(value, str):
        return
    cookie_file = Path(value)
    with _COOKIE_STAGE_LOCK:
        if cookie_file not in _STAGED_COOKIE_FILES:
            return
        _STAGED_COOKIE_FILES.remove(cookie_file)
    try:
        cookie_file.unlink()
    except OSError:
        pass


def _staged_cookie_file(cookie_file: Path) -> Path:
    """Return a private writable copy for a read-only cookie source."""
    with _COOKIE_STAGE_LOCK:
        fd, staged_name = tempfile.mkstemp(
            prefix="ttml-ytdlp-cookies-",
            suffix=".txt",
        )
        os.close(fd)
        staged = Path(staged_name)
        try:
            shutil.copyfile(cookie_file, staged)
            os.chmod(staged, 0o600)
        except OSError as exc:
            try:
                staged.unlink()
            except OSError:
                pass
            raise DownloadError(
                "could not copy the configured yt-dlp cookie file to a writable "
                f"temporary file: {cookie_file}"
            ) from exc

        _STAGED_COOKIE_FILES.add(staged)
        atexit.register(_cleanup_staged_cookie_files)
        return staged


def _cookie_file_is_netscape(cookie_file: Path) -> bool:
    """Return whether a cookie export has Netscape's seven-column shape."""
    try:
        lines = cookie_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False

    saw_header = False
    saw_cookie = False
    for line in lines:
        if not line.strip():
            continue
        if line.startswith("#HttpOnly_"):
            pass
        elif line.startswith("#"):
            saw_header = saw_header or "netscape http cookie file" in line.casefold()
            continue
        if len(line.split("\t")) != 7:
            return False
        saw_cookie = True
    return saw_header or saw_cookie


def _ytdlp_cookie_options() -> dict[str, str]:
    """Return yt-dlp cookie options, failing clearly for a stale configured path."""
    configured = _configured_ytdlp_cookie_file()
    if not configured:
        return {}
    cookie_file = Path(configured).expanduser()
    if not cookie_file.is_file():
        raise DownloadError(
            "configured yt-dlp cookie file does not exist: "
            f"{cookie_file} (set TTML_FIXER_YTDLP_COOKIE_FILE to a Netscape cookie export)"
        )
    if not _cookie_file_is_netscape(cookie_file):
        raise DownloadError(
            "configured yt-dlp cookie file is not a Netscape-format cookies file: "
            f"{cookie_file} (re-export cookies as a Netscape cookie export)"
        )
    if not _cookie_file_is_writable(cookie_file):
        logger.warning(
            "Configured yt-dlp cookie file is read-only; using a writable "
            "temporary copy: %s",
            cookie_file,
        )
        cookie_file = _staged_cookie_file(cookie_file)
    return {"cookiefile": str(cookie_file)}


def _cookie_file_has_youtube_auth(cookie_file: Path) -> bool:
    """Return whether a Netscape export has account cookies sent to YouTube.

    Google account cookies scoped only to ``.google.com`` are not sent to
    ``youtube.com`` and therefore cannot authenticate yt-dlp there.
    """
    try:
        lines = cookie_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    for line in lines:
        if not line or (line.startswith("#") and not line.startswith("#HttpOnly_")):
            continue
        fields = line.split("\t")
        if len(fields) != 7:
            continue
        domain = fields[0].removeprefix("#HttpOnly_").lstrip(".").casefold()
        name = fields[5]
        if (
            (domain == "youtube.com" or domain.endswith(".youtube.com"))
            and name in _YOUTUBE_AUTH_COOKIE_NAMES
        ):
            return True
    return False


def _ytdlp_auth_options() -> dict[str, Any]:
    """Return yt-dlp options for cookie files or configured browser cookies.

    Cookie-capable clients need both a JavaScript runtime and yt-dlp's EJS
    challenge solver to resolve YouTube's player formats. Use the embedded web
    client explicitly: current default clients can select ``web_safari`` and
    YouTube then forces SABR streaming, leaving the audio formats without
    downloadable URLs and causing ``Requested format is not available``.
    """
    browser_value = env_str(ENV_YTDLP_COOKIES_FROM_BROWSER, "").strip()
    try:
        cookie_options: Any = _ytdlp_cookie_options()
    except DownloadError as exc:
        if not browser_value:
            if "does not exist:" in str(exc):
                raise DownloadError(
                    f"{exc}; {ENV_YTDLP_COOKIE_FILE} does not point to a readable file"
                ) from exc
            raise
        logger.warning(
            "%s; falling back to %s",
            exc,
            ENV_YTDLP_COOKIES_FROM_BROWSER,
        )
        cookie_options = {}

    if browser_value:
        cookie_options["cookiesfrombrowser"] = _parse_browser_cookie_source(
            browser_value
        )
    if not cookie_options:
        return {}
    return {
        **cookie_options,
        "extractor_args": {
            "youtube": {
                "player_client": ["web_embedded"],
            },
        },
        "js_runtimes": {"deno": {}},
        # Current yt-dlp releases do not download the EJS solver unless a
        # remote component source is explicitly allowed.  The solver is cached
        # by yt-dlp after the first download.
        "remote_components": {"ejs:github"},
    }


def _ytdlp_search_sync(
    search_query: str,
    source: str = "music",
) -> dict[str, Any]:
    """Search YouTube Music or generic YouTube through yt-dlp's Python API."""
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:
        raise DownloadError("yt-dlp is not installed") from exc

    if source == "music":
        _resolve_public_host("music.youtube.com")
        url = "https://music.youtube.com/search?" + urllib.parse.urlencode(
            {"q": search_query}
        )
    elif source == "youtube":
        _resolve_public_host("www.youtube.com")
        # Generic YouTube search exposes uploader and duration even in flat
        # mode, and finds public uploads that YouTube Music search omits.
        url = f"ytsearch10:{search_query}"
    else:
        raise ValueError(f"unknown YouTube search source: {source}")
    options: Any = {
        "extract_flat": "in_playlist",
        "playlistend": 10,
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "ignoreerrors": True,
    }
    auth_options = _ytdlp_auth_options()
    options.update(auth_options)
    try:
        with YoutubeDL(options) as ydl:
            return cast(dict[str, Any], ydl.extract_info(url, download=False) or {})
    finally:
        _cleanup_staged_cookie_option(auth_options)


def _ytdlp_download_match_filter(
    info: dict[str, Any],
    expected_duration_ms: int | None,
) -> str | None:
    """Reject playlist and obviously long-form results before audio transfer."""
    if _is_playlist_entry(info):
        return "playlist result"
    duration_ms = _entry_duration_ms(info)
    if duration_ms is not None and not _search_duration_plausible(
        duration_ms,
        expected_duration_ms,
    ):
        return (
            "search duration is implausible: "
            f"candidate={info.get('title')!r}, "
            f"expected_duration_s={(expected_duration_ms or 0) / 1000.0:.1f}, "
            f"resolved_duration_s={duration_ms / 1000.0:.1f}"
        )
    return None


def _ytdlp_download_sync(
    url: str,
    workdir: Path,
    fmt: str,
    *,
    expected_duration_ms: int | None = None,
) -> None:
    """Download and post-process one candidate through yt-dlp's API."""
    if _is_playlist_url(url):
        raise DownloadError(f"refusing to download playlist URL: {url}")
    if not _is_supported_video_url(url):
        raise DownloadError("refusing to download a non-YouTube or insecure URL")
    host = urllib.parse.urlsplit(url).hostname
    if not host:
        raise DownloadError("refusing to download a URL without a host")
    _resolve_public_host(host)
    try:
        from yt_dlp import YoutubeDL

        from .media_tools import ensure_media_tools

        ffmpeg_path, _ = ensure_media_tools()
    except ImportError as exc:
        raise DownloadError("yt-dlp is not installed") from exc
    except MediaToolsError as exc:
        raise DownloadError(str(exc)) from exc

    predownload_rejections: list[str] = []

    def match_filter(info: dict[str, Any]) -> str | None:
        reason = _ytdlp_download_match_filter(info, expected_duration_ms)
        if reason:
            predownload_rejections.append(reason)
        return reason

    # ``ensure_media_tools`` normally returns a native path, but keeping this
    # conversion tolerant of Windows-style paths makes the yt-dlp boundary
    # predictable in cross-platform callers and tests.
    ffmpeg_dir = str(Path(ffmpeg_path).parent)
    if "\\" in ffmpeg_path or (len(ffmpeg_path) > 1 and ffmpeg_path[1] == ":"):
        ffmpeg_dir = ntpath.dirname(ffmpeg_path) or ffmpeg_dir

    auth_options = _ytdlp_auth_options()
    options: Any = {
        "noplaylist": True,
        # yt-dlp resolves the video metadata before downloading formats. This
        # filter uses that resolved duration to stop long-form uploads before
        # any audio bytes are transferred, even when search metadata was flat.
        "match_filter": match_filter,
        # Never fall back to a muxed video format.  The pipeline only accepts
        # audio, and a video fallback can hide an extraction/authentication
        # failure until post-processing.
        "format": "bestaudio",
        "outtmpl": str(workdir / "%(title)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
        "ffmpeg_location": ffmpeg_dir,
        **auth_options,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": fmt,
                "preferredquality": "0",
            }
        ],
    }
    try:
        with YoutubeDL(options) as ydl:
            ydl.download([url])
    finally:
        _cleanup_staged_cookie_option(auth_options)
    if predownload_rejections:
        raise DownloadError(
            "Candidate rejected before download: "
            + predownload_rejections[-1]
        )


def _parse_candidates(
    payload: str | dict[str, Any],
    *,
    expected_title: str | None = None,
) -> list[_SearchCandidate]:
    try:
        data = json.loads(payload) if isinstance(payload, str) else payload
    except json.JSONDecodeError as exc:
        raise DownloadError("YouTube Music search returned invalid JSON") from exc
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        entries = [data] if isinstance(data, dict) else []
    candidates: list[_SearchCandidate] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if _is_playlist_entry(entry):
            logger.debug("Skipping playlist search result: %r", entry.get("title"))
            continue
        url = _entry_url(entry)
        title = entry.get("title")
        if not url or not isinstance(title, str) or not title.strip():
            continue
        if _is_placeholder_title(title) and not _placeholder_title_matches(
            title, expected_title
        ):
            logger.debug("Skipping placeholder search result: %r", title)
            continue
        candidates.append(
            _SearchCandidate(
                url=url,
                title=title.strip(),
                artists=_as_artists(entry),
                duration_ms=_entry_duration_ms(entry),
                album=entry.get("album") if isinstance(entry.get("album"), str) else None,
            )
        )
    return candidates


async def _search_youtube_music(
    search_query: str,
    *,
    title: str | None,
    artists: list[str],
    duration_ms: int | None,
    album: str | None,
    workdir: Path,
    return_candidates: bool = False,
) -> _SearchCandidate | list[_SearchCandidate]:
    """Search YouTube Music and return the best candidate or all ranked ones."""
    queries = [search_query]
    # ``download_and_verify`` passes the fully combined metadata query. Add
    # narrower variants because YouTube Music's search ranking can bury an
    # underground track when an album or collaborator token is misspelled.
    if title or artists or album or search_query:
        queries = _build_search_queries(
            search_query,
            title=title,
            artists=artists,
            album=album,
        ) or queries

    async def run_query(
        query_priority: int,
        query_variant: str,
        source: str,
        gate: asyncio.Semaphore,
    ) -> tuple[int, str, str, list[_SearchCandidate], str | None]:
        async with gate:
            try:
                result = await _run_search_bounded_async(
                    _ytdlp_search_sync,
                    query_variant,
                    source,
                    timeout=YTDLP_SEARCH_TIMEOUT_S,
                )
                return (
                    query_priority,
                    query_variant,
                    source,
                    _parse_candidates(result, expected_title=title),
                    None,
                )
            except Exception as exc:
                return query_priority, query_variant, source, [], str(exc)

    search_gate = asyncio.Semaphore(ytdlp_search_concurrency())
    search_results = await asyncio.gather(
        *(
            run_query(query_priority, query_variant, source, search_gate)
            for query_priority, query_variant in enumerate(queries)
            for source in ("music", "youtube")
        )
    )
    candidates_by_url: dict[str, tuple[_SearchCandidate, int]] = {}
    failures: list[str] = []
    for query_priority, query_variant, source, found, error in search_results:
        if error:
            failures.append(f"{source}:{query_variant!r}: {error}")
        for candidate in found:
            candidate_key = _candidate_key(candidate.url)
            existing = candidates_by_url.get(candidate_key)
            if existing is None:
                candidates_by_url[candidate_key] = (candidate, query_priority)
                continue
            previous, previous_priority = existing
            previous_quality = (
                len(previous.artists) * 2
                + int(previous.duration_ms is not None)
                + int(previous.album is not None)
            )
            candidate_quality = (
                len(candidate.artists) * 2
                + int(candidate.duration_ms is not None)
                + int(candidate.album is not None)
            )
            richer = candidate if candidate_quality > previous_quality else previous
            candidates_by_url[candidate_key] = (
                richer,
                min(query_priority, previous_priority),
            )

    candidates = list(candidates_by_url.values())
    if not candidates:
        detail = "; ".join(failures[-(len(queries) * 2):])
        raise DownloadError(
            f'No YouTube Music result found for "{search_query}"'
            + (f" ({detail})" if detail else "")
        )
    # Search result order is a weak signal. A later punctuation-normalised or
    # narrower query can find a much better recording than the first broad
    # query, so rank by deterministic metadata evidence first and retain query
    # priority only as a tie-breaker.
    ranked = sorted(
        candidates,
        key=lambda item: (
            -_candidate_score(
                item[0],
                title=title,
                artists=artists,
                duration_ms=duration_ms,
                album=album,
            ),
            item[1],
        ),
    )
    ranked_candidates = [candidate for candidate, _priority in ranked]
    selected = ranked_candidates[0]
    logger.info(
        "Selected YouTube Music result %r for %r (%d candidates)",
        selected.title,
        search_query,
        len(ranked_candidates),
    )
    return ranked_candidates if return_candidates else selected


async def _attempt_candidate(
    index: int,
    candidate: _SearchCandidate,
    *,
    workdir: Path,
    fmt: str,
    expected_duration_ms: int | None,
    expected_title: str | None,
    artists: list[str],
    expected_isrc: str | None,
    expected_album: str | None = None,
    expected_version_tags: list[str] | None = None,
) -> _CandidateAttempt:
    """Download and verify one candidate in its isolated attempt directory."""
    attempt_dir = workdir / f"attempt-{index:02d}"
    try:
        if _is_placeholder_title(candidate.title) and not _placeholder_title_matches(
            candidate.title, expected_title
        ):
            raise DownloadError(
                f"Search candidate rejected: placeholder title={candidate.title!r}"
            )
        identity_title = _title_for_identity(expected_title)
        if identity_title or expected_version_tags:
            # Title conflicts are deterministic from search metadata and cannot
            # be repaired by downloading the file. Reject them before spending
            # time on yt-dlp, while leaving duration metadata to the wider
            # stale-tolerant guard below and authoritative file probe after it.
            from .lyrics_providers.ranker import recording_identity_gate, version_tags

            identity = recording_identity_gate(
                title=identity_title,
                candidate_title=candidate.title,
                expected_version=expected_version_tags or version_tags(
                    identity_title, expected_album
                ),
                candidate_version=version_tags(candidate.title, candidate.album),
            )
            if not identity.accepted:
                reason_label = (
                    "Search metadata title is implausible"
                    if "title_conflict" in identity.reasons
                    else "Search metadata identity is implausible"
                )
                raise DownloadError(
                    f"{reason_label}: "
                    f"candidate={candidate.title!r}, expected_title={identity_title!r}, "
                    f"reasons={', '.join(identity.reasons)}"
                )
        if not _search_duration_plausible(
            candidate.duration_ms,
            expected_duration_ms,
        ):
            expected_s = (expected_duration_ms or 0) / 1000.0
            observed_s = (candidate.duration_ms or 0) / 1000.0
            raise DownloadError(
                "Search metadata duration is implausible: "
                f"candidate={candidate.title!r}, expected_duration_s={expected_s:.1f}, "
                f"search_duration_s={observed_s:.1f}"
            )
        attempt_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Trying YouTube Music candidate %d: %r (%s)",
            index,
            candidate.title,
            candidate.url,
        )
        await _run_bounded_async(
            _ytdlp_download_sync,
            candidate.url,
            attempt_dir,
            fmt,
            expected_duration_ms=expected_duration_ms,
            timeout=YTDLP_TIMEOUT_S,
        )

        audio = _find_audio(attempt_dir, fmt)
        if audio is None:
            raise DownloadError(
                f"yt-dlp reported success but no .{fmt} file was found"
            )

        duration_s = await _probe_duration(audio)
        logger.info("Downloaded candidate %s (%.1fs)", audio.name, duration_s)
        _verify_downloaded_candidate(
            candidate,
            duration_s,
            expected_duration_ms=expected_duration_ms,
            expected_title=expected_title,
            artists=artists,
            expected_isrc=expected_isrc,
            expected_album=expected_album,
            expected_version_tags=expected_version_tags,
        )

        # Give every successful concurrent attempt a unique root-level name.
        # The caller can then select the best-ranked success and remove the rest.
        if audio.parent == workdir:
            destination = audio
        else:
            destination = workdir / f"selected-{index:02d}-{audio.name}"
            if destination.exists():
                destination.unlink()
            shutil.move(str(audio), str(destination))
        return _CandidateAttempt(index, candidate, destination, duration_s)
    except Exception as exc:
        return _CandidateAttempt(index, candidate, error=str(exc))
    finally:
        shutil.rmtree(attempt_dir, ignore_errors=True)


async def download_and_verify(
    query: str | None,
    expected_duration_ms: Optional[int],
    *,
    workdir: Optional[Path] = None,
    fmt: str = "wav",
    expected_title: str | None = None,
    expected_artists: list[str] | None = None,
    expected_album: str | None = None,
    expected_isrc: str | None = None,
    expected_version_tags: list[str] | None = None,
    spotify_uri: str | None = None,
) -> tuple[Path, float]:
    """Search YouTube Music by track metadata, download, and verify audio."""
    if not ENABLED:
        raise DownloadError("Downloading is disabled (TTML_FIXER_ENABLE_DOWNLOAD=false)")
    artists = expected_artists or []
    search_query = _build_search_query(
        query,
        title=expected_title,
        artists=artists,
        album=expected_album,
    )
    if not search_query:
        raise DownloadError("Track title or search query is required")

    workdir = workdir or Path(tempfile.mkdtemp(prefix="ttml-dl-"))
    workdir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Searching YouTube Music for title=%r artist=%r album=%r uri=%r into %s",
        expected_title,
        artists,
        expected_album,
        spotify_uri,
        workdir,
    )

    searched = await _search_youtube_music(
        search_query,
        title=expected_title,
        artists=artists,
        duration_ms=expected_duration_ms,
        album=expected_album,
        workdir=workdir,
        return_candidates=True,
    )
    candidates = searched if isinstance(searched, list) else [searched]
    failures: list[str] = []
    attempt_limit = max(1, download_concurrency())
    for batch_start in range(0, len(candidates), attempt_limit):
        batch = candidates[batch_start:batch_start + attempt_limit]
        attempts = await asyncio.gather(*(
            _attempt_candidate(
                batch_start + offset + 1,
                candidate,
                workdir=workdir,
                fmt=fmt,
                expected_duration_ms=expected_duration_ms,
                expected_title=expected_title,
                artists=artists,
                expected_isrc=expected_isrc,
                expected_album=expected_album,
                expected_version_tags=expected_version_tags,
            )
            for offset, candidate in enumerate(batch)
        ))
        successes = [attempt for attempt in attempts if attempt.audio is not None]
        bot_challenges = [
            attempt for attempt in attempts
            if _is_youtube_bot_challenge(attempt.error)
        ]
        for attempt in attempts:
            if attempt.error:
                failures.append(f"{attempt.candidate.title!r}: {attempt.error}")
                logger.warning(
                    "Candidate %d/%d rejected, trying next result: %s",
                    attempt.index,
                    len(candidates),
                    attempt.error,
                )
        if bot_challenges and not successes:
            shutil.rmtree(workdir, ignore_errors=True)
            raise DownloadError(_youtube_auth_guidance())
        if successes:
            winner = min(successes, key=lambda attempt: attempt.index)
            for attempt in successes:
                if (
                    attempt is not winner
                    and attempt.audio is not None
                    and attempt.audio != winner.audio
                ):
                    try:
                        attempt.audio.unlink(missing_ok=True)
                    except OSError:
                        pass
            return winner.audio, winner.duration_s  # type: ignore[return-value]

    shutil.rmtree(workdir, ignore_errors=True)
    summary = "; ".join(failures[-10:])
    raise DownloadError(
        f"No acceptable YouTube Music recording found after trying "
        f"{len(candidates)} candidate(s): {summary}"
    )


def _verify_downloaded_candidate(
    candidate: _SearchCandidate,
    duration_s: float,
    *,
    expected_duration_ms: int | None,
    expected_title: str | None,
    artists: list[str],
    expected_isrc: str | None,
    expected_album: str | None = None,
    expected_version_tags: list[str] | None = None,
) -> None:
    """Reject one downloaded candidate while allowing the caller to retry."""
    identity_title = _title_for_identity(expected_title)
    if identity_title or artists or expected_version_tags:
        from .lyrics_providers.ranker import recording_identity_gate, version_tags

        observed_duration_ms = round(duration_s * 1000)
        identity = recording_identity_gate(
            title=identity_title,
            artists=artists,
            candidate_title=candidate.title,
            candidate_artists=candidate.artists,
            expected_duration_ms=expected_duration_ms,
            # Search metadata can be stale; the downloaded file is authoritative.
            observed_duration_ms=observed_duration_ms,
            expected_isrc=expected_isrc,
            expected_version=expected_version_tags or version_tags(
                identity_title, expected_album
            ),
            candidate_version=version_tags(candidate.title, candidate.album),
        )
        if not identity.accepted:
            detail = (
                f"candidate={candidate.title!r}, "
                f"expected_duration_ms={expected_duration_ms}, "
                f"observed_duration_ms={observed_duration_ms}, "
                f"tolerance_ms={max(8000, round((expected_duration_ms or 0) * 0.05))}"
            )
            raise DownloadError(
                "Recording identity mismatch: "
                + ", ".join(identity.reasons)
                + " ("
                + detail
                + ")"
            )

    if expected_duration_ms is not None:
        expected_s = expected_duration_ms / 1000.0
        if not _duration_matches(duration_s, expected_s):
            raise DownloadError(
                f"Duration mismatch: downloaded {duration_s:.1f}s vs expected "
                f"{expected_s:.1f}s (outside tolerance "
                f"{DURATION_TOLERANCE_PCT}% / {DURATION_TOLERANCE_ABS_S}s). "
                f"This is likely a different version (live/remix)."
            )


def _decode(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _describe_failure(result: Any, operation: str) -> str:
    """Format a library-like failure object for compatibility diagnostics."""
    stderr = _decode(getattr(result, "stderr", None)).strip()
    stdout = _decode(getattr(result, "stdout", None)).strip()
    tail = (stderr or stdout or "<no output>")[-600:]
    return f"{operation} failed ({getattr(result, 'returncode', '?')}): {tail}"


def _duration_matches(downloaded_s: float, expected_s: float) -> bool:
    if expected_s <= 0:
        return True
    slack = max(
        expected_s * DURATION_TOLERANCE_PCT / 100.0,
        DURATION_TOLERANCE_ABS_S,
    )
    return abs(downloaded_s - expected_s) <= slack


def _search_duration_plausible(
    candidate_duration_ms: int | None,
    expected_duration_ms: int | None,
) -> bool:
    """Allow stale search metadata, but reject obvious long-form mismatches.

    Search metadata is not authoritative, so this intentionally uses a much
    wider window than downloaded-file verification. It only prevents expensive
    audiobook, podcast, and multi-hour video candidates from being downloaded.
    """
    if (
        candidate_duration_ms is None
        or candidate_duration_ms <= 0
        or expected_duration_ms is None
        or expected_duration_ms <= 0
    ):
        return True
    expected_s = expected_duration_ms / 1000.0
    candidate_s = candidate_duration_ms / 1000.0
    slack = SEARCH_DURATION_SLACK_S
    return (
        candidate_s >= max(expected_s * SEARCH_DURATION_MIN_RATIO, expected_s - slack)
        and candidate_s <= max(expected_s * SEARCH_DURATION_MAX_RATIO, expected_s + slack)
    )


def _find_audio(workdir: Path, fmt: str) -> Optional[Path]:
    """Return the audio file yt-dlp wrote, preferring the requested format."""
    candidates = sorted(workdir.rglob(f"*.{fmt}"))
    if candidates:
        return candidates[0]
    for ext in ("wav", "mp3", "m4a", "flac", "ogg", "opus"):
        candidates = sorted(workdir.rglob(f"*.{ext}"))
        if candidates:
            return candidates[0]
    return None


async def _probe_duration(path: Path) -> float:
    try:
        return await _run_bounded_async(
            probe_duration,
            path,
            timeout=FFPROBE_TIMEOUT_S,
        )
    except MediaToolsError as exc:
        raise DownloadError(f"could not probe duration of {path}: {exc}") from exc


async def cleanup_dir(workdir: Path) -> None:
    """Remove a download workdir, swallowing cleanup errors."""
    if workdir is None:
        return
    try:
        await asyncio.to_thread(shutil.rmtree, workdir, True)
    except Exception:
        pass
