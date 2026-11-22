from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class LineTiming:
    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class WordTiming:
    word: str
    start_ms: int
    end_ms: int


@dataclass
class LyricsCandidate:
    provider: str
    provider_id: str | None = None
    track_name: str = ""
    artists: list[str] = field(default_factory=list)
    album: str | None = None
    duration_ms: int | None = None
    isrc: str | None = None
    language: str | None = None
    plain_lyrics: str | None = None
    lines: list[LineTiming] | None = None
    words: list[WordTiming] | None = None
    instrumental: bool | None = None
    license_or_terms: str | None = None
    attribution: str | None = None
    fetched_at: str = ""
    provenance: dict = field(default_factory=dict)

    @property
    def recording_id(self) -> str | None:
        """Return the provider's stable recording identifier, when present."""
        value = (
            self.provenance.get("recording_id")
            or self.provenance.get("provider_recording_id")
            or self.provenance.get("spotify_id")
        )
        return str(value) if value is not None else None


@dataclass(frozen=True)
class ConsensusSpan:
    """A lyric span selected without changing the provider's visible text.

    ``alternatives`` contains normalized comparison text only. Raw alternatives
    are intentionally not retained in the consensus object, which keeps the
    resolver from becoming an accidental lyric redistribution cache.
    """

    text: str
    providers: tuple[str, ...]
    disputed: bool = False
    state: str = "sung"
    line_index: int = 0
    alternatives: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProviderConsensus:
    """Auditable provider resolution result.

    The selected candidate remains the only source of output text. Consensus
    spans are evidence and provenance, not a license to synthesize lyrics.
    """

    selected: LyricsCandidate | None
    ranked: tuple[object, ...] = ()
    spans: tuple[ConsensusSpan, ...] = ()
    decision: str = "review"
    reason: str = ""

    @property
    def lyrics(self) -> str | None:
        if self.selected is None:
            return None
        if self.selected.plain_lyrics:
            return self.selected.plain_lyrics
        if self.selected.lines:
            return "\n".join(line.text for line in self.selected.lines)
        return None


class LyricsProvider(Protocol):
    name: str

    async def search(
        self,
        *,
        title: str,
        artists: list[str],
        album: str | None = None,
        duration_ms: int | None = None,
        isrc: str | None = None,
    ) -> list[LyricsCandidate]: ...
