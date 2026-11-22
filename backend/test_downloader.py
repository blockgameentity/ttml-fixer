"""Unit tests for the YouTube Music / yt-dlp downloader.

Run: uv run pytest test_downloader.py
"""

from __future__ import annotations

import asyncio
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, "src")

from ttml_fixer.services import downloader  # noqa: E402


@pytest.fixture(autouse=True)
def _fake_public_dns(monkeypatch):
    def public_dns(_host, port, **_kwargs):
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("8.8.8.8", port),
            )
        ]

    monkeypatch.setattr(downloader.socket, "getaddrinfo", public_dns)


def test_command_executor_bounds_concurrent_library_operations(monkeypatch) -> None:
    active = 0
    maximum = 0
    lock = threading.Lock()

    def fake_run():
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.04)
        with lock:
            active -= 1
        return None

    monkeypatch.setenv("TTML_FIXER_DOWNLOAD_CONCURRENCY", "2")
    async def run_batch():
        await asyncio.gather(*(
            downloader._run_bounded_async(
                fake_run,
                timeout=10,
            )
            for _ in range(6)
        ))

    asyncio.run(run_batch())
    assert maximum == 2


def test_ytdlp_concurrency_defaults_are_fast_but_conservative(monkeypatch) -> None:
    from ttml_fixer import constants

    monkeypatch.delenv("TTML_FIXER_DOWNLOAD_CONCURRENCY", raising=False)
    monkeypatch.delenv("TTML_FIXER_YTDLP_SEARCH_CONCURRENCY", raising=False)

    assert constants.download_concurrency() == 4
    assert constants.ytdlp_search_concurrency() == 6


def test_ytdlp_search_uses_embedded_api(monkeypatch) -> None:
    calls = []

    class FakeYoutubeDL:
        def __init__(self, options):
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download):
            assert url.startswith("https://music.youtube.com/search?")
            assert not download
            return {"entries": []}

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    assert downloader._ytdlp_search_sync("Daft Punk One More Time") == {"entries": []}
    assert calls[0]["extract_flat"] == "in_playlist"
    assert calls[0]["playlistend"] == 10


def test_ytdlp_search_passes_cookie_file_from_environment(
    monkeypatch, tmp_path: Path,
) -> None:
    calls = []
    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

    class FakeYoutubeDL:
        def __init__(self, options):
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download):
            return {"entries": []}

    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))
    monkeypatch.delenv("TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER", raising=False)
    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))

    downloader._ytdlp_search_sync("Song Artist")

    assert calls[0]["cookiefile"] == str(cookie_file)
    assert "cookiesfrombrowser" not in calls[0]


def test_ytdlp_missing_cookie_file_falls_back_to_configured_browser(
    monkeypatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv(
        "TTML_FIXER_YTDLP_COOKIE_FILE",
        str(tmp_path / "missing-cookies.txt"),
    )
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER", "Edge:Default")

    options = downloader._ytdlp_auth_options()
    assert options["cookiesfrombrowser"] == ("edge", "Default", None, None)
    assert options["extractor_args"] == {
        "youtube": {"player_client": ["web_embedded"]},
    }
    assert options["js_runtimes"] == {"deno": {}}


def test_ytdlp_missing_cookie_file_without_fallback_is_configuration_error(
    monkeypatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv(
        "TTML_FIXER_YTDLP_COOKIE_FILE",
        str(tmp_path / "missing-cookies.txt"),
    )
    monkeypatch.delenv("TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER", raising=False)

    with pytest.raises(downloader.DownloadError, match="does not point to a readable file"):
        downloader._ytdlp_auth_options()


def test_ytdlp_cookie_file_is_added_to_options(monkeypatch, tmp_path: Path) -> None:
    cookie_file = tmp_path / "youtube-cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))

    assert downloader._ytdlp_cookie_options() == {"cookiefile": str(cookie_file)}


def test_ytdlp_read_only_cookie_file_is_staged_for_cookie_updates(
    monkeypatch, tmp_path: Path,
) -> None:
    cookie_file = tmp_path / "youtube-cookies.txt"
    contents = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tFALSE\t0\tYSC\tvisitor\n"
    cookie_file.write_text(contents, encoding="utf-8")
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))
    monkeypatch.setattr(downloader, "_cookie_file_is_writable", lambda _path: False)

    try:
        options = downloader._ytdlp_cookie_options()
        staged = Path(options["cookiefile"])
        assert staged != cookie_file
        assert staged.read_text(encoding="utf-8") == contents
    finally:
        downloader._cleanup_staged_cookie_files()

    assert not staged.exists()


def test_ytdlp_search_cleans_up_staged_read_only_cookie_file(
    monkeypatch, tmp_path: Path,
) -> None:
    calls = []
    cookie_file = tmp_path / "youtube-cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))
    monkeypatch.setattr(downloader, "_cookie_file_is_writable", lambda _path: False)

    class FakeYoutubeDL:
        def __init__(self, options):
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download):
            return {"entries": []}

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    downloader._ytdlp_search_sync("Song Artist")

    staged = Path(calls[0]["cookiefile"])
    assert staged != cookie_file
    assert not staged.exists()


def test_ytdlp_download_cleans_up_staged_cookie_on_failure(
    monkeypatch, tmp_path: Path,
) -> None:
    calls = []
    cookie_file = tmp_path / "youtube-cookies.txt"
    contents = "# Netscape HTTP Cookie File\n"
    cookie_file.write_text(contents, encoding="utf-8")
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))
    monkeypatch.setattr(downloader, "_cookie_file_is_writable", lambda _path: False)
    monkeypatch.setattr(
        "ttml_fixer.services.media_tools.ensure_media_tools",
        lambda: (r"C:\\ffmpeg\\ffmpeg.exe", r"C:\\ffmpeg\\ffprobe.exe"),
    )

    class FakeYoutubeDL:
        def __init__(self, options):
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def download(self, urls):
            raise RuntimeError("simulated yt-dlp failure")

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    with pytest.raises(RuntimeError, match="simulated yt-dlp failure"):
        downloader._ytdlp_download_sync(
            "https://music.youtube.com/watch?v=abc", tmp_path, "wav"
        )

    staged = Path(calls[0]["cookiefile"])
    assert staged != cookie_file
    assert not staged.exists()
    assert cookie_file.read_text(encoding="utf-8") == contents


def test_ytdlp_rejects_malformed_cookie_file(monkeypatch, tmp_path: Path) -> None:
    cookie_file = tmp_path / "youtube-cookies.txt"
    cookie_file.write_text("SOCS\tCAI\n", encoding="utf-8")
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))

    with pytest.raises(downloader.DownloadError, match="not a Netscape-format"):
        downloader._ytdlp_cookie_options()


def test_cookie_auth_uses_embedded_client_and_enables_challenge_solver(
    monkeypatch, tmp_path: Path,
) -> None:
    cookie_file = tmp_path / "youtube-cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))

    options = downloader._ytdlp_auth_options()

    assert options["cookiefile"] == str(cookie_file)
    assert options["extractor_args"] == {
        "youtube": {"player_client": ["web_embedded"]},
    }
    assert options["js_runtimes"] == {"deno": {}}
    assert options["remote_components"] == {"ejs:github"}


def test_cookie_auth_diagnostic_requires_youtube_scoped_account_cookie(
    monkeypatch, tmp_path: Path,
) -> None:
    cookie_file = tmp_path / "youtube-cookies.txt"
    cookie_file.write_text(
        "# Netscape HTTP Cookie File\n"
        ".google.com\tTRUE\t/\tTRUE\t1999999999\tSAPISID\tsecret\n"
        ".youtube.com\tTRUE\t/\tTRUE\t1999999999\tYSC\tvisitor\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))

    assert not downloader._cookie_file_has_youtube_auth(cookie_file)
    assert "being passed to yt-dlp" in downloader._youtube_auth_guidance()
    assert "no YouTube-scoped account authentication cookies" in (
        downloader._youtube_auth_guidance()
    )

    cookie_file.write_text(
        cookie_file.read_text(encoding="utf-8")
        + ".youtube.com\tTRUE\t/\tTRUE\t1999999999\tSAPISID\tsecret\n",
        encoding="utf-8",
    )
    assert downloader._cookie_file_has_youtube_auth(cookie_file)


def test_missing_ytdlp_cookie_file_fails_clearly(monkeypatch, tmp_path: Path) -> None:
    cookie_file = tmp_path / "missing-cookies.txt"
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIE_FILE", str(cookie_file))

    with pytest.raises(downloader.DownloadError, match="cookie file does not exist"):
        downloader._ytdlp_cookie_options()


def test_ytdlp_download_uses_ffmpeg_postprocessor(monkeypatch, tmp_path: Path) -> None:
    calls = []

    class FakeYoutubeDL:
        def __init__(self, options):
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def download(self, urls):
            assert urls == ["https://music.youtube.com/watch?v=abc"]

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    monkeypatch.delenv("TTML_FIXER_YTDLP_COOKIE_FILE", raising=False)
    monkeypatch.setenv("TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER", "chrome:Profile 1")
    monkeypatch.setattr(
        "ttml_fixer.services.media_tools.ensure_media_tools",
        lambda: (r"C:\ffmpeg\ffmpeg.exe", r"C:\ffmpeg\ffprobe.exe"),
    )
    downloader._ytdlp_download_sync(
        "https://music.youtube.com/watch?v=abc", tmp_path, "wav"
    )
    assert calls[0]["ffmpeg_location"] == r"C:\ffmpeg"
    assert calls[0]["format"] == "bestaudio"
    assert calls[0]["cookiesfrombrowser"] == ("chrome", "Profile 1", None, None)
    assert calls[0]["extractor_args"] == {
        "youtube": {"player_client": ["web_embedded"]},
    }
    assert calls[0]["postprocessors"][0]["preferredcodec"] == "wav"
    assert calls[0]["match_filter"](
        {
            "title": "Psychosis",
            "duration": 312.7,
            "webpage_url": "https://music.youtube.com/watch?v=abc",
        }
    ) is None


def test_ytdlp_match_filter_rejects_long_video_before_download(
    monkeypatch, tmp_path: Path,
) -> None:
    calls = []

    class FakeYoutubeDL:
        def __init__(self, options):
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def download(self, urls):
            reason = calls[0]["match_filter"](
                {
                    "title": "Psychosis",
                    "duration": 312.7,
                    "webpage_url": urls[0],
                }
            )
            assert reason is not None
            assert "resolved_duration_s=312.7" in reason

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    monkeypatch.setattr(
        "ttml_fixer.services.media_tools.ensure_media_tools",
        lambda: (r"C:\ffmpeg\ffmpeg.exe", r"C:\ffmpeg\ffprobe.exe"),
    )

    with pytest.raises(downloader.DownloadError, match="rejected before download"):
        downloader._ytdlp_download_sync(
            "https://music.youtube.com/watch?v=abc",
            tmp_path,
            "wav",
            expected_duration_ms=151_000,
        )


def test_parse_candidates_and_metadata() -> None:
    payload = (
        '{"entries": [{"id": "abc", "title": "One More Time", '
        '"artist": "Daft Punk", "duration": 320.0}]}'
    )
    candidates = downloader._parse_candidates(payload)
    assert len(candidates) == 1
    assert candidates[0].url == "https://music.youtube.com/watch?v=abc"
    assert candidates[0].artists == ("Daft Punk",)
    assert candidates[0].duration_ms == 320000


def test_parse_candidates_skips_placeholder_titles_and_preserves_source_url() -> None:
    payload = {
        "entries": [
            {
                "id": "placeholder-1",
                "title": "-Insert song title here-",
                "webpage_url": "https://www.youtube.com/watch?v=placeholder-1",
            },
            {
                "id": "placeholder-2",
                "title": '"Song Title Here" - original track - HD',
                "webpage_url": "https://music.youtube.com/watch?v=placeholder-2",
            },
            {
                "id": "placeholder-3",
                "title": "Put title of song here",
            },
            {
                "id": "real-video",
                "title": "One More Time",
                "artist": "Daft Punk",
                "webpage_url": "https://www.youtube.com/watch?v=real-video",
            },
        ],
    }

    candidates = downloader._parse_candidates(payload)

    assert [candidate.title for candidate in candidates] == ["One More Time"]
    assert candidates[0].url == "https://www.youtube.com/watch?v=real-video"


def test_parse_candidates_keeps_placeholder_title_when_it_matches_requested_track() -> None:
    payload = {
        "entries": [
            {
                "id": "literal-placeholder-title",
                "title": "insert song title here",
                "artist": "GR4H4M",
                "duration": 109.0,
                "webpage_url": "https://www.youtube.com/watch?v=literal-placeholder-title",
            },
        ],
    }

    candidates = downloader._parse_candidates(
        payload,
        expected_title="insert song title here",
    )

    assert len(candidates) == 1
    assert candidates[0].title == "insert song title here"


def test_parse_candidates_skips_playlist_results() -> None:
    payload = {
        "entries": [
            {
                "_type": "playlist",
                "id": "PL123",
                "title": "In Your Head (playlist)",
                "url": "https://music.youtube.com/playlist?list=PL123",
            },
            {
                "id": "video123",
                "title": "In Your Head",
                "artist": "Artist",
                "duration": 192.0,
                "webpage_url": "https://music.youtube.com/watch?v=video123&list=PL123",
            },
        ],
    }

    candidates = downloader._parse_candidates(payload)

    assert [candidate.title for candidate in candidates] == ["In Your Head"]
    assert candidates[0].url.endswith("v=video123&list=PL123")


@pytest.mark.parametrize(
    "url",
    [
        "http://www.youtube.com/watch?v=abc",
        "https://youtube.com.evil.invalid/watch?v=abc",
        "https://user@youtube.com/watch?v=abc",
        "https://youtube.com:8443/watch?v=abc",
        "https://youtube.com/redirect?q=http://127.0.0.1/admin",
        "https://127.0.0.1/watch?v=abc",
    ],
)
def test_parse_candidates_rejects_non_video_or_non_youtube_urls(url: str) -> None:
    assert downloader._parse_candidates(
        {"entries": [{"title": "Track", "webpage_url": url}]}
    ) == []


def test_resolved_private_or_loopback_addresses_are_rejected():
    for target in ("127.0.0.1", "10.0.0.2", "::1", "169.254.1.2"):
        def resolver(*_args, _target=target, **_kwargs):
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    (_target, 443),
                )
            ]

        with pytest.raises(downloader.DownloadError, match="non-public"):
            downloader._resolve_public_host("music.youtube.com", resolver=resolver)

    def public_resolver(*_args, **_kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("8.8.8.8", 443))
        ]

    assert downloader._resolve_public_host(
        "music.youtube.com", resolver=public_resolver
    ) == (
        "8.8.8.8",
    )


def test_untrusted_download_redirect_target_is_rejected_before_ytdlp(
    tmp_path: Path,
) -> None:
    with pytest.raises(downloader.DownloadError, match="non-YouTube or insecure"):
        downloader._ytdlp_download_sync(
            "https://youtube.com/redirect?q=http://127.0.0.1/admin",
            tmp_path,
            "wav",
        )


def test_playlist_download_is_rejected_before_ytdlp(monkeypatch, tmp_path: Path) -> None:
    class UnexpectedYoutubeDL:
        def __init__(self, options):
            raise AssertionError("playlist URL reached yt-dlp")

    monkeypatch.setitem(
        sys.modules,
        "yt_dlp",
        SimpleNamespace(YoutubeDL=UnexpectedYoutubeDL),
    )

    with pytest.raises(downloader.DownloadError, match="refusing to download playlist"):
        downloader._ytdlp_download_sync(
            "https://music.youtube.com/playlist?list=PL123",
            tmp_path,
            "wav",
        )


def test_search_duration_rejects_oversized_playlist_like_result() -> None:
    assert not downloader._search_duration_plausible(369_000, 192_000)
    # Search metadata may be stale, so a modest discrepancy remains eligible
    # for download and authoritative post-download verification.
    assert downloader._search_duration_plausible(240_000, 180_000)


def test_search_query_prefers_metadata() -> None:
    query = downloader._build_search_query(
        "https://open.spotify.com/track/ignored",
        title="One More Time",
        artists=["Daft Punk"],
        album="Discovery",
    )
    assert query == "One More Time Daft Punk Discovery"


def test_search_queries_include_narrow_artist_and_album_variants() -> None:
    queries = downloader._build_search_queries(
        "fallback",
        title="Pro",
        artists=["4TUNAT", "Mascey"],
        album="YARDMAN",
    )

    assert queries == [
        "Pro 4TUNAT Mascey YARDMAN",
        "Pro 4TUNAT Mascey",
        "Pro 4TUNAT",
        "4TUNAT Pro",
        "Pro YARDMAN",
        "Pro",
        "fallback",
    ]


def test_search_queries_expand_separator_titles_without_dropping_original() -> None:
    queries = downloader._build_search_queries(
        "fallback",
        title="Pictures/Collide",
        artists=["Teddy Bushara"],
        album="lost & found",
    )

    assert queries[:2] == [
        "Pictures/Collide Teddy Bushara lost & found",
        "Pictures Collide Teddy Bushara lost & found",
    ]
    assert "Pictures/Collide Teddy Bushara" in queries
    assert "Pictures Collide Teddy Bushara" in queries
    assert len(queries) == len(set(queries))


def test_placeholder_expected_title_does_not_reject_real_recording(
    monkeypatch, tmp_path: Path,
) -> None:
    candidate = downloader._SearchCandidate(
        url="https://www.youtube.com/watch?v=real-recording",
        title="Real Song",
        artists=("Artist",),
        duration_ms=180_000,
    )

    async def fake_search(*args, **kwargs):
        return candidate

    async def fake_run(operation, url, attempt_dir, fmt, **kwargs):
        (attempt_dir / f"real-recording.{fmt}").touch()

    def fake_find_audio(attempt_dir: Path, fmt: str):
        return attempt_dir / f"real-recording.{fmt}"

    async def fake_probe(audio: Path):
        return 180.0

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)
    monkeypatch.setattr(downloader, "_find_audio", fake_find_audio)
    monkeypatch.setattr(downloader, "_probe_duration", fake_probe)

    path, duration = asyncio.run(
        downloader.download_and_verify(
            "Artist Album",
            180_000,
            workdir=tmp_path,
            expected_title="Insert song title here",
            expected_artists=["Artist"],
            expected_album="Album",
        )
    )

    assert path == tmp_path / "selected-01-real-recording.wav"
    assert duration == 180.0


def test_search_deduplicates_same_video_across_youtube_hosts(
    monkeypatch, tmp_path: Path,
) -> None:
    async def fake_run(operation, query, source, *args, **kwargs):
        host = "music.youtube.com" if source == "music" else "www.youtube.com"
        return {
            "entries": [{
                "id": "same-video",
                "title": "Song",
                "artist": "Artist",
                "duration": 180,
                "webpage_url": f"https://{host}/watch?v=same-video",
            }],
        }

    monkeypatch.setattr(downloader, "_run_search_bounded_async", fake_run)

    results = asyncio.run(
        downloader._search_youtube_music(
            "Song Artist",
            title="Song",
            artists=["Artist"],
            duration_ms=180_000,
            album=None,
            workdir=tmp_path,
            return_candidates=True,
        )
    )

    assert isinstance(results, list)
    assert len(results) == 1
    assert results[0].url == "https://music.youtube.com/watch?v=same-video"


def test_search_queries_run_with_bounded_concurrency(monkeypatch, tmp_path: Path) -> None:
    active = 0
    maximum = 0
    lock = threading.Lock()

    async def fake_run(operation, query, *args, **kwargs):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        await asyncio.sleep(0.03)
        with lock:
            active -= 1
        return {
            "entries": [{
                "id": "v" + "".join(char for char in query if char.isalnum())[-10:],
                "title": "Pro",
                "artist": "Artist",
                "duration": 180,
            }],
        }

    monkeypatch.setattr(downloader, "ytdlp_search_concurrency", lambda: 2)
    monkeypatch.setattr(downloader, "_run_search_bounded_async", fake_run)

    results = asyncio.run(
        downloader._search_youtube_music(
            "Pro Artist",
            title="Pro",
            artists=["Artist"],
            duration_ms=180_000,
            album=None,
            workdir=tmp_path,
            return_candidates=True,
        )
    )

    assert maximum == 2
    assert isinstance(results, list)
    assert len(results) == 3


def test_metadata_query_results_rank_before_unrelated_title_only_matches(
    monkeypatch, tmp_path: Path,
) -> None:
    async def fake_run(operation, query, source, *args, **kwargs):
        if query == "Pro 4TUNAT Mascey YARDMAN" and source == "youtube":
            return {
                "entries": [{
                    "id": "intended",
                    "title": "Pro",
                    "uploader": "4TUNAT",
                    "duration": 146,
                }],
            }
        if query == "Pro":
            return {
                "entries": [{
                    "id": "unrelated",
                    "title": "PRO",
                }],
            }
        return {"entries": []}

    monkeypatch.setattr(downloader, "_run_search_bounded_async", fake_run)

    results = asyncio.run(
        downloader._search_youtube_music(
            "Pro 4TUNAT Mascey YARDMAN",
            title="Pro",
            artists=["4TUNAT", "Mascey"],
            duration_ms=146_000,
            album="YARDMAN",
            workdir=tmp_path,
            return_candidates=True,
        )
    )

    assert isinstance(results, list)
    assert results[0].url.endswith("watch?v=intended")
    assert results[0].artists == ("4TUNAT",)
    assert results[-1].url.endswith("watch?v=unrelated")


def test_search_rank_prefers_identity_score_over_earlier_unrelated_result(
    monkeypatch, tmp_path: Path,
) -> None:
    async def fake_run(operation, query, source, *args, **kwargs):
        if query == "Pictures/Collide Teddy Bushara lost & found":
            return {
                "entries": [{
                    "id": "unrelated",
                    "title": "Color Blind",
                    "uploader": "Teddy Bushara",
                    "duration": 115,
                }],
            }
        if query == "Pictures Collide Teddy Bushara lost & found":
            return {
                "entries": [{
                    "id": "intended",
                    "title": "Pictures Collide",
                    "uploader": "Teddy Bushara",
                    "duration": 115,
                }],
            }
        return {"entries": []}

    monkeypatch.setattr(downloader, "_run_search_bounded_async", fake_run)

    results = asyncio.run(
        downloader._search_youtube_music(
            "Pictures/Collide Teddy Bushara lost & found",
            title="Pictures/Collide",
            artists=["Teddy Bushara"],
            duration_ms=115_000,
            album="lost & found",
            workdir=tmp_path,
            return_candidates=True,
        )
    )

    assert isinstance(results, list)
    assert results[0].url.endswith("watch?v=intended")


def test_candidate_downloads_run_in_parallel_and_choose_best_rank(monkeypatch, tmp_path: Path) -> None:
    active = 0
    maximum = 0
    lock = threading.Lock()
    candidates = [
        downloader._SearchCandidate(
            url="https://music.youtube.com/watch?v=one",
            title="Song",
            artists=("Artist",),
        ),
        downloader._SearchCandidate(
            url="https://music.youtube.com/watch?v=two",
            title="Song",
            artists=("Artist",),
        ),
        downloader._SearchCandidate(
            url="https://music.youtube.com/watch?v=three",
            title="Song",
            artists=("Artist",),
        ),
    ]

    async def fake_search(*args, **kwargs):
        return candidates

    async def fake_run(operation, url, cwd, fmt, **kwargs):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        await asyncio.sleep(0.03)
        (cwd / "Song.wav").touch()
        with lock:
            active -= 1
        return None

    async def fake_probe(*args):
        return 180.0

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.setattr(downloader.shutil, "which", lambda _: "available")
    monkeypatch.setattr(downloader, "download_concurrency", lambda: 2)
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)
    monkeypatch.setattr(downloader, "_probe_duration", fake_probe)

    path, duration = asyncio.run(
        downloader.download_and_verify(
            "Song Artist",
            180_000,
            workdir=tmp_path,
            expected_title="Song",
            expected_artists=["Artist"],
        )
    )

    assert maximum == 2
    assert path == tmp_path / "selected-01-Song.wav"
    assert not (tmp_path / "selected-02-Song.wav").exists()
    assert duration == 180.0


def test_download_verification_uses_downloaded_duration_not_search_metadata(
    monkeypatch, tmp_path: Path,
) -> None:
    candidate = downloader._SearchCandidate(
        url="https://music.youtube.com/watch?v=abc",
        title="Song",
        artists=("Artist",),
        # Flat-playlist metadata can be stale even when the selected upload
        # and downloaded audio are the expected recording.
        duration_ms=240_000,
        album=None,
    )
    audio = tmp_path / "Song.wav"
    audio.touch()

    async def fake_search(*args, **kwargs):
        return candidate

    async def fake_run(*args, **kwargs):
        return None

    async def fake_probe(*args):
        return 180.0

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.setattr(downloader.shutil, "which", lambda _: "available")
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)
    monkeypatch.setattr(downloader, "_find_audio", lambda *args: audio)
    monkeypatch.setattr(downloader, "_probe_duration", fake_probe)

    path, duration = asyncio.run(
        downloader.download_and_verify(
            "Song Artist",
            180_000,
            workdir=tmp_path,
            expected_title="Song",
            expected_artists=["Artist"],
        )
    )

    assert path == audio
    assert duration == 180.0


def test_duration_identity_failure_reports_expected_and_observed_values(
    monkeypatch, tmp_path: Path,
) -> None:
    candidate = downloader._SearchCandidate(
        url="https://music.youtube.com/watch?v=abc",
        title="Song",
        artists=("Artist",),
        duration_ms=180_000,
        album=None,
    )
    audio = tmp_path / "Song.wav"
    audio.touch()

    async def fake_search(*args, **kwargs):
        return candidate

    async def fake_run(*args, **kwargs):
        return None

    async def fake_probe(*args):
        return 180.7

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.setattr(downloader.shutil, "which", lambda _: "available")
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)
    monkeypatch.setattr(downloader, "_find_audio", lambda *args: audio)
    monkeypatch.setattr(downloader, "_probe_duration", fake_probe)

    with pytest.raises(downloader.DownloadError, match=(
        r"duration_conflict.*expected_duration_ms=240000.*"
        r"observed_duration_ms=180700"
    )):
        asyncio.run(
            downloader.download_and_verify(
                "Song Artist",
                240_000,
                workdir=tmp_path,
                expected_title="Song",
                expected_artists=["Artist"],
            )
        )


def test_download_retries_alternatives_after_duration_conflict(
    monkeypatch, tmp_path: Path,
) -> None:
    candidates = [
        downloader._SearchCandidate(
            url="https://music.youtube.com/watch?v=wrong",
            title="Song",
            artists=("Artist",),
            duration_ms=240_000,
            album=None,
        ),
        downloader._SearchCandidate(
            url="https://music.youtube.com/watch?v=right",
            title="Song",
            artists=("Artist",),
            duration_ms=180_000,
            album=None,
        ),
    ]
    downloaded_urls: list[str] = []

    async def fake_search(*args, **kwargs):
        return candidates

    async def fake_run(operation, url, attempt_dir, fmt, **kwargs):
        downloaded_urls.append(url)
        return None

    def fake_find_audio(attempt_dir: Path, fmt: str):
        audio = attempt_dir / f"{attempt_dir.name}.{fmt}"
        audio.touch()
        return audio

    async def fake_probe(audio: Path):
        return 240.0 if audio.parent.name == "attempt-01" else 180.0

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.setattr(downloader.shutil, "which", lambda _: "available")
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)
    monkeypatch.setattr(downloader, "_find_audio", fake_find_audio)
    monkeypatch.setattr(downloader, "_probe_duration", fake_probe)

    path, duration = asyncio.run(
        downloader.download_and_verify(
            "Song Artist",
            180_000,
            workdir=tmp_path,
            expected_title="Song",
            expected_artists=["Artist"],
        )
    )

    assert downloaded_urls == [
        "https://music.youtube.com/watch?v=wrong",
        "https://music.youtube.com/watch?v=right",
    ]
    assert path == tmp_path / "selected-02-attempt-02.wav"
    assert path.exists()
    assert duration == 180.0


def test_download_stops_retrying_candidates_after_youtube_bot_challenge(
    monkeypatch, tmp_path: Path,
) -> None:
    candidates = [
        downloader._SearchCandidate(
            url=f"https://music.youtube.com/watch?v={index}",
            title=f"Song {index}",
            artists=("Artist",),
            duration_ms=180_000,
        )
        for index in range(1, 6)
    ]
    attempted_urls: list[str] = []

    async def fake_search(*args, **kwargs):
        return candidates

    async def fake_run(operation, url, attempt_dir, fmt, **kwargs):
        attempted_urls.append(url)
        raise RuntimeError(
            "Sign in to confirm you’re not a bot. "
            "Use --cookies-from-browser or --cookies for the authentication"
        )

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.delenv("TTML_FIXER_YTDLP_COOKIE_FILE", raising=False)
    monkeypatch.delenv("TTML_FIXER_YTDLP_COOKIES_FROM_BROWSER", raising=False)
    monkeypatch.setattr(downloader, "download_concurrency", lambda: 2)
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)

    with pytest.raises(downloader.DownloadError, match="backend/.env"):
        asyncio.run(
            downloader.download_and_verify(
                "Song Artist",
                180_000,
                workdir=tmp_path,
                expected_title="Song",
                expected_artists=["Artist"],
            )
        )

    assert attempted_urls == [
        "https://music.youtube.com/watch?v=1",
        "https://music.youtube.com/watch?v=2",
    ]


def test_download_skips_gross_search_duration_mismatch_before_download(
    monkeypatch, tmp_path: Path,
) -> None:
    candidates = [
        downloader._SearchCandidate(
            url="https://music.youtube.com/watch?v=audiobook",
            title="Full Audiobook",
            artists=("Wrong",),
            duration_ms=11_494_000,
        ),
        downloader._SearchCandidate(
            url="https://music.youtube.com/watch?v=right",
            title="Song",
            artists=("Artist",),
            duration_ms=122_000,
        ),
    ]
    downloaded_urls: list[str] = []

    async def fake_search(*args, **kwargs):
        return candidates

    async def fake_run(operation, url, attempt_dir, fmt, **kwargs):
        downloaded_urls.append(url)

    def fake_find_audio(attempt_dir: Path, fmt: str):
        audio = attempt_dir / f"{attempt_dir.name}.{fmt}"
        audio.touch()
        return audio

    async def fake_probe(audio: Path):
        return 122.0

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.setattr(downloader.shutil, "which", lambda _: "available")
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)
    monkeypatch.setattr(downloader, "_find_audio", fake_find_audio)
    monkeypatch.setattr(downloader, "_probe_duration", fake_probe)

    path, duration = asyncio.run(
        downloader.download_and_verify(
            "Song Artist",
            122_000,
            workdir=tmp_path,
            expected_title="Song",
            expected_artists=["Artist"],
        )
    )

    assert downloaded_urls == ["https://music.youtube.com/watch?v=right"]
    assert path == tmp_path / "selected-02-attempt-02.wav"
    assert duration == 122.0


def test_download_skips_title_conflicts_before_download(
    monkeypatch, tmp_path: Path,
) -> None:
    candidates = [
        downloader._SearchCandidate(
            url="https://www.youtube.com/watch?v=wrong-title",
            title="Hell Nah",
            artists=("Artist",),
            duration_ms=None,
        ),
        downloader._SearchCandidate(
            url="https://www.youtube.com/watch?v=right-title",
            title="Dies Irae",
            artists=("Artist",),
            duration_ms=108_000,
        ),
    ]
    downloaded_urls: list[str] = []

    async def fake_search(*args, **kwargs):
        return candidates

    async def fake_run(operation, url, attempt_dir, fmt, **kwargs):
        downloaded_urls.append(url)

    def fake_find_audio(attempt_dir: Path, fmt: str):
        audio = attempt_dir / f"{attempt_dir.name}.{fmt}"
        audio.touch()
        return audio

    async def fake_probe(audio: Path):
        return 108.0

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.setattr(downloader, "download_concurrency", lambda: 1)
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)
    monkeypatch.setattr(downloader, "_find_audio", fake_find_audio)
    monkeypatch.setattr(downloader, "_probe_duration", fake_probe)

    path, duration = asyncio.run(
        downloader.download_and_verify(
            "Dies Irae Artist",
            108_000,
            workdir=tmp_path,
            expected_title="Dies Irae",
            expected_artists=["Artist"],
        )
    )

    assert downloaded_urls == [
        "https://www.youtube.com/watch?v=right-title",
    ]
    assert path == tmp_path / "selected-02-attempt-02.wav"
    assert duration == 108.0


def test_download_rejects_version_conflicts_before_download(
    monkeypatch, tmp_path: Path,
) -> None:
    candidates = [
        downloader._SearchCandidate(
            url="https://www.youtube.com/watch?v=remix",
            title="Song (Remix)",
            artists=("Artist",),
            duration_ms=180_000,
        ),
        downloader._SearchCandidate(
            url="https://www.youtube.com/watch?v=clean",
            title="Song",
            artists=("Artist",),
            duration_ms=180_000,
        ),
    ]
    downloaded_urls: list[str] = []

    async def fake_search(*args, **kwargs):
        return candidates

    async def fake_run(operation, url, attempt_dir, fmt, **kwargs):
        downloaded_urls.append(url)

    def fake_find_audio(attempt_dir: Path, fmt: str):
        audio = attempt_dir / f"{attempt_dir.name}.{fmt}"
        audio.touch()
        return audio

    async def fake_probe(audio: Path):
        return 180.0

    monkeypatch.setattr(downloader, "ENABLED", True)
    monkeypatch.setattr(downloader, "download_concurrency", lambda: 1)
    monkeypatch.setattr(downloader, "_search_youtube_music", fake_search)
    monkeypatch.setattr(downloader, "_run_bounded_async", fake_run)
    monkeypatch.setattr(downloader, "_find_audio", fake_find_audio)
    monkeypatch.setattr(downloader, "_probe_duration", fake_probe)

    path, duration = asyncio.run(
        downloader.download_and_verify(
            "Song Artist",
            180_000,
            workdir=tmp_path,
            expected_title="Song",
            expected_artists=["Artist"],
            expected_version_tags=["clean"],
        )
    )

    assert downloaded_urls == ["https://www.youtube.com/watch?v=clean"]
    assert path == tmp_path / "selected-02-attempt-02.wav"
    assert duration == 180.0


def test_failure_message_contains_operation_and_output() -> None:
    result = SimpleNamespace(
        returncode=1,
        stderr=b"ERROR: unavailable",
        stdout=b"",
    )
    msg = downloader._describe_failure(result, "YouTube Music search")
    assert "YouTube Music search failed (1)" in msg
    assert "unavailable" in msg


def test_failure_tail_is_bounded() -> None:
    result = SimpleNamespace(returncode=2, stderr=b"x" * 5000, stdout=b"")
    msg = downloader._describe_failure(result, "YouTube Music download")
    assert len(msg) < 700
