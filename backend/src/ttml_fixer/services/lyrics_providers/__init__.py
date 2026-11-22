"""Lyrics provider contracts and deterministic candidate selection.

Provider responses are inputs, not timing truth. The pipeline should preserve
the selected provider and confidence while still refining all timestamps
against the supplied recording.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from .base import (
    ConsensusSpan as ProviderConsensusSpan,
)
from .base import (
    LineTiming,
    LyricsCandidate,
    LyricsProvider,
    ProviderConsensus,
    WordTiming,
)
from .lrclib import LRCLIBProvider
from .ranker import (
    CandidateDecision,
    CandidateScore,
    RecordingIdentityDecision,
    build_line_consensus,
    normalize_text,
    rank_candidates,
    recording_identity_gate,
    resolve_provider_consensus,
    version_tags,
)


async def collect_provider_candidates(
    providers: Sequence[LyricsProvider],
    *,
    title: str,
    artists: list[str],
    album: str | None = None,
    duration_ms: int | None = None,
    isrc: str | None = None,
) -> list[LyricsCandidate]:
    """Query enabled adapters concurrently, dropping provider failures.

    Adapter responses are retained only for the current resolution request.
    Callers must apply each provider's terms before persisting or displaying
    returned lyric text.
    """
    if not providers:
        return []
    results = await asyncio.gather(
        *(
            provider.search(
                title=title,
                artists=artists,
                album=album,
                duration_ms=duration_ms,
                isrc=isrc,
            )
            for provider in providers
        ),
        return_exceptions=True,
    )
    candidates: list[LyricsCandidate] = []
    for result in results:
        # ``return_exceptions=True`` yields ``BaseException`` instances too
        # (``CancelledError`` is not an ``Exception``), so test the wider type
        # and never iterate a non-sequence result.
        if isinstance(result, BaseException) or not isinstance(result, Sequence):
            continue
        candidates.extend(
            candidate for candidate in result if isinstance(candidate, LyricsCandidate)
        )
    return candidates


__all__ = [
    "LyricsCandidate",
    "LineTiming",
    "WordTiming",
    "LyricsProvider",
    "ProviderConsensusSpan",
    "ProviderConsensus",
    "LRCLIBProvider",
    "CandidateDecision",
    "CandidateScore",
    "RecordingIdentityDecision",
    "build_line_consensus",
    "rank_candidates",
    "normalize_text",
    "recording_identity_gate",
    "resolve_provider_consensus",
    "version_tags",
    "collect_provider_candidates",
]
