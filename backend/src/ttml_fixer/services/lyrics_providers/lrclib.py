"""Small LRCLIB adapter using its documented public API.

The adapter is intentionally dependency-free and does not scrape any private
endpoint. Returned line timestamps are soft anchors only.
"""

from __future__ import annotations

import asyncio
import json
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from .base import LineTiming, LyricsCandidate


class LRCLIBProvider:
    name = "lrclib"
    endpoint = "https://lrclib.net/api/get"

    def __init__(self, *, timeout_s: float = 8.0):
        self.timeout_s = timeout_s

    async def search(
        self,
        *,
        title: str,
        artists: list[str],
        album: str | None = None,
        duration_ms: int | None = None,
        isrc: str | None = None,
    ) -> list[LyricsCandidate]:
        params = {"track_name": title, "artist_name": ", ".join(artists)}
        if album:
            params["album_name"] = album
        if duration_ms:
            params["duration"] = str(round(duration_ms / 1000))
        url = f"{self.endpoint}?{urllib.parse.urlencode(params)}"
        try:
            payload = await asyncio.to_thread(self._get_json, url)
        except Exception:
            return []
        return self._candidates_from_payload(
            payload,
            title=title,
            artists=artists,
            album=album,
            duration_ms=duration_ms,
            isrc=isrc,
        )

    def _candidates_from_payload(
        self,
        payload: object,
        *,
        title: str,
        artists: list[str],
        album: str | None,
        duration_ms: int | None,
        isrc: str | None,
    ) -> list[LyricsCandidate]:
        rows = payload if isinstance(payload, list) else [payload]
        candidates: list[LyricsCandidate] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            candidate = self._candidate_from_row(
                row,
                title=title,
                artists=artists,
                album=album,
                duration_ms=duration_ms,
                isrc=isrc,
            )
            if candidate.plain_lyrics or candidate.lines or candidate.instrumental:
                candidates.append(candidate)
        return candidates

    def _candidate_from_row(
        self,
        payload: dict,
        *,
        title: str,
        artists: list[str],
        album: str | None,
        duration_ms: int | None,
        isrc: str | None,
    ) -> LyricsCandidate:
        candidate_duration_ms = self._duration_ms(payload.get("duration"), default=duration_ms)
        lines = self._parse_lines(payload.get("syncedLyrics"), duration_ms=candidate_duration_ms)
        artist_name = payload.get("artistName")
        parsed_artists = [part.strip() for part in str(artist_name or "").split(",") if part.strip()]
        provider_id = str(payload.get("id")) if payload.get("id") is not None else None
        return LyricsCandidate(
            provider=self.name,
            provider_id=provider_id,
            track_name=str(payload.get("trackName") or title),
            artists=parsed_artists or artists,
            album=payload.get("albumName") or album,
            duration_ms=candidate_duration_ms,
            isrc=isrc,
            plain_lyrics=payload.get("plainLyrics") or None,
            lines=lines,
            instrumental=payload.get("instrumental"),
            license_or_terms="LRCLIB API terms; verify lyric rights before redistribution",
            attribution="LRCLIB",
            fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            provenance={
                "endpoint": self.endpoint,
                "provider_recording_id": provider_id,
                "timing_is_soft_anchor": True,
                "has_synced_lyrics": bool(payload.get("syncedLyrics")),
                "has_plain_lyrics": bool(payload.get("plainLyrics")),
            },
        )

    def _get_json(self, url: str) -> object:
        request = urllib.request.Request(url, headers={"User-Agent": "ttml-fixer/0.1"})
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _duration_ms(value: object, *, default: int | None = None) -> int | None:
        try:
            if value is None or value == "":
                return default
            return int(round(float(value) * 1000))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _parse_lines(value: object, *, duration_ms: int | None = None) -> list[LineTiming] | None:
        if not isinstance(value, str) or not value.strip():
            return None
        starts: dict[int, str] = {}
        for raw in value.splitlines():
            if not raw.startswith("[") or "]" not in raw:
                continue
            tags = re.findall(r"\[([^\]]+)\]", raw)
            text = re.sub(r"^(?:\[[^\]]+\])+", "", raw).strip()
            if not text:
                continue
            for stamp in tags:
                start = LRCLIBProvider._parse_stamp_ms(stamp)
                if start is not None:
                    starts[start] = text
        ordered = sorted(starts.items())
        out = [
            LineTiming(
                text=text,
                start_ms=start,
                end_ms=LRCLIBProvider._line_end_ms(ordered, i, start, duration_ms),
            )
            for i, (start, text) in enumerate(ordered)
        ]
        return out or None

    @staticmethod
    def _parse_stamp_ms(stamp: str) -> int | None:
        try:
            mins, secs = stamp.split(":", 1)
            return round((int(mins) * 60 + float(secs)) * 1000)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _line_end_ms(starts: list[tuple[int, str]], index: int, start_ms: int, duration_ms: int | None) -> int:
        if index + 1 < len(starts):
            return max(start_ms, starts[index + 1][0])
        if duration_ms is not None and duration_ms > start_ms:
            return duration_ms
        return start_ms
