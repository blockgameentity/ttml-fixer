from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

from .base import ConsensusSpan, LyricsCandidate, ProviderConsensus

_VERSION_TAGS = {
    "live": ("live", "concert", "session"),
    "remix": ("remix", "mix", "edit"),
    "acoustic": ("acoustic", "unplugged"),
    "instrumental": ("instrumental",),
    "karaoke": ("karaoke",),
    "cover": ("cover",),
    "demo": ("demo",),
    "remaster": ("remaster", "remastered"),
    "radio_edit": ("radio edit", "radio version", "single edit", "edit"),
    # These are distinct recordings. Do not collapse clean and explicit into a
    # single compatibility label, or their lyrics/TTML caches can collide.
    "explicit": ("explicit",),
    "clean": ("clean",),
    "censored": ("censored",),
}


class CandidateDecision(str, Enum):
    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


def normalize_text(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value or "")
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", folded.casefold()).strip()


def _tokens(value: str) -> set[str]:
    return {token for token in normalize_text(value).split() if token}


def _title_match(expected: str, candidate: str) -> str | None:
    """Classify an exact or bounded wrapper match between two titles.

    Search providers frequently wrap a title with an artist, collaborator, or
    labels such as ``Official Audio``. A raw token-subset check is too loose,
    though: a long film or corporate title can contain the requested words by
    accident and then be downloaded. Limit the amount of wrapper text while
    retaining the permissive behavior needed for ordinary uploads.
    """
    expected_n = normalize_text(expected)
    candidate_n = normalize_text(candidate)
    if not expected_n or not candidate_n:
        return None
    expected_tokens = _tokens(expected)
    candidate_tokens = _tokens(candidate)
    if candidate_n == expected_n:
        return "exact"
    if expected_tokens and expected_tokens <= candidate_tokens:
        expected_word_count = len(expected_n.split())
        candidate_word_count = len(candidate_n.split())
        extra_word_count = max(0, candidate_word_count - expected_word_count)
        if extra_word_count <= max(5, expected_word_count * 2 + 1):
            return "partial"
        return None
    overlap = len(expected_tokens & candidate_tokens) / max(
        1, len(expected_tokens | candidate_tokens)
    )
    return "partial" if overlap >= 0.6 else None


def _normalize_artist(value: str) -> str:
    """Normalize provider artist names and remove YouTube channel suffixes."""
    normalized = normalize_text(value)
    return re.sub(r"\s+(?:topic|vevo)$", "", normalized).strip()


def _version_tags(*values: str | None) -> set[str]:
    text = " ".join(normalize_text(v or "") for v in values)
    tokens = set(text.split())
    found: set[str] = set()
    for tag, aliases in _VERSION_TAGS.items():
        if any(
            normalize_text(alias) in text
            and (" " in normalize_text(alias) or normalize_text(alias) in tokens)
            for alias in aliases
        ):
            found.add(tag)
    return found


def version_tags(*values: str | None) -> frozenset[str]:
    """Public, deterministic version-tag extraction for identity checks."""
    return frozenset(_version_tags(*values))


def _artist_overlap(expected: Iterable[str], candidate: Iterable[str]) -> float:
    expected_names = {_normalize_artist(a) for a in expected if _normalize_artist(a)}
    candidate_names = {_normalize_artist(a) for a in candidate if _normalize_artist(a)}
    exact_names = expected_names & candidate_names
    if exact_names:
        # Search results often expose only the primary YouTube Topic channel,
        # while Spotify supplied every collaborator. An exact known artist is
        # strong partial evidence; title and downloaded duration remain
        # independent gates against a wrong recording.
        return len(exact_names) / min(len(expected_names), len(candidate_names))
    expected_tokens = set().union(*(_tokens(a) for a in expected)) if expected else set()
    candidate_tokens = set().union(*(_tokens(a) for a in candidate)) if candidate else set()
    if not expected_tokens or not candidate_tokens:
        return 0.0
    return len(expected_tokens & candidate_tokens) / len(expected_tokens | candidate_tokens)


@dataclass(frozen=True)
class CandidateScore:
    candidate: LyricsCandidate
    score: int
    reasons: tuple[str, ...]
    decision: CandidateDecision = CandidateDecision.REVIEW
    rejected: bool = False


def rank_candidates(
    candidates: list[LyricsCandidate],
    *,
    title: str,
    artists: list[str],
    duration_ms: int | None = None,
    isrc: str | None = None,
    album: str | None = None,
    provider_recording_id: str | None = None,
    min_accept_score: int = 60,
) -> list[CandidateScore]:
    """Rank candidates with transparent identity/version evidence.

    Scores are intentionally not probabilities. Callers must retain the score,
    reasons, and decision. Rejected candidates should not seed alignment unless a
    human explicitly overrides the recording identity check.
    """
    title_n = normalize_text(title)
    artist_set = {normalize_text(a) for a in artists if normalize_text(a)}
    expected_version_tags = _version_tags(title, album)
    out: list[CandidateScore] = []
    for candidate in candidates:
        score = 0
        reasons: list[str] = []
        hard_reject = False

        if isrc and candidate.isrc:
            if isrc.casefold() == candidate.isrc.casefold():
                score += 100
                reasons.append("exact_isrc")
            else:
                score -= 100
                reasons.append("isrc_conflict")
                hard_reject = True

        candidate_recording_id = candidate.recording_id
        if provider_recording_id and candidate_recording_id:
            if str(provider_recording_id) == str(candidate_recording_id):
                score += 80
                reasons.append("exact_provider_recording_id")
            else:
                score -= 80
                reasons.append("provider_recording_id_conflict")
                hard_reject = True

        title_match = _title_match(title, candidate.track_name)
        if title_match == "exact" and title_n:
            score += 30
            reasons.append("exact_title")
        elif title_match == "partial":
            # YouTube uploads commonly prefix the song with the artist and
            # suffix it with labels such as ``(Lyrics)`` or collaborators.
            # Require every expected title token and bound wrapper noise, so
            # unrelated long-form titles remain conflicts.
            score += 12
            reasons.append("partial_title")
        elif title_n and normalize_text(candidate.track_name):
            score -= 35
            reasons.append("title_conflict")

        candidate_artists = {normalize_text(a) for a in candidate.artists if normalize_text(a)}
        if artist_set and candidate_artists == artist_set:
            score += 30
            reasons.append("exact_artists")
        elif artists and candidate.artists:
            overlap = _artist_overlap(artists, candidate.artists)
            if overlap >= 0.5:
                score += 12
                reasons.append("partial_artists")
            else:
                score -= 35
                reasons.append("artist_conflict")

        if album and candidate.album and normalize_text(album) == normalize_text(candidate.album):
            score += 10
            reasons.append("album_match")

        if duration_ms and candidate.duration_ms:
            delta = abs(candidate.duration_ms - duration_ms)
            if delta <= 500:
                score += 40
                reasons.append("duration_within_500ms")
            elif delta <= 2000:
                score += 20
                reasons.append("duration_within_2s")
            elif delta > max(5000, duration_ms * 0.05):
                score -= 80
                reasons.append("duration_conflict")
                hard_reject = True
            else:
                score -= 20
                reasons.append("duration_uncertain")

        candidate_version_tags = _version_tags(candidate.track_name, candidate.album)
        if candidate_version_tags:
            if candidate_version_tags == expected_version_tags:
                score += 25
                reasons.append("version_tags_agree")
            elif (
                candidate_version_tags - expected_version_tags
                or expected_version_tags - candidate_version_tags
            ):
                score -= 60
                reasons.append("version_tags_conflict")
                hard_reject = True

        if candidate.instrumental is True and (
            candidate.plain_lyrics or candidate.lines or candidate.words
        ):
            score -= 50
            reasons.append("instrumental_with_lyrics_conflict")
            hard_reject = True

        if candidate.provenance.get("rights_allowed") is False:
            score -= 1000
            reasons.append("rights_not_authorized")
            hard_reject = True

        if hard_reject:
            decision = CandidateDecision.REJECT
        elif score >= min_accept_score and not any(r.endswith("conflict") for r in reasons):
            decision = CandidateDecision.ACCEPT
        else:
            decision = CandidateDecision.REVIEW
        out.append(
            CandidateScore(
                candidate, score, tuple(reasons), decision, decision == CandidateDecision.REJECT
            )
        )
    return sorted(out, key=lambda item: item.score, reverse=True)


def lyric_lines(candidate: LyricsCandidate) -> list[str]:
    if candidate.lines:
        return [line.text for line in candidate.lines if line.text.strip()]
    if candidate.plain_lyrics:
        return [line.strip() for line in candidate.plain_lyrics.splitlines() if line.strip()]
    return []


def build_line_consensus(candidates: list[LyricsCandidate]) -> list[ConsensusSpan]:
    """Build a conservative line-level consensus without inventing lyrics.

    This intentionally only selects exact normalized line agreement at the same
    relative line index. Disagreements are surfaced as disputed spans with the
    highest-ranked original text preserved for downstream ASR checks.
    """
    indexed = [(candidate, lyric_lines(candidate)) for candidate in candidates]
    if not indexed:
        return []

    # Align each provider's line sequence to the longest sequence. Relative
    # line indexes are not reliable when one provider omits an intro or chorus.
    anchor_candidate, anchor_lines = max(indexed, key=lambda item: len(item[1]))
    aligned: list[list[tuple[int, str] | None]] = [
        [(i, line) for i, line in enumerate(anchor_lines)]
    ]
    for candidate, lines in indexed:
        if candidate is anchor_candidate:
            continue
        matcher = __import__("difflib").SequenceMatcher(
            None,
            [normalize_text(line) for line in anchor_lines],
            [normalize_text(line) for line in lines],
            autojunk=False,
        )
        row: list[tuple[int, str] | None] = [None] * len(anchor_lines)
        # Keep exact matches, but also pair equal-length replacement blocks so
        # a disputed spelling remains visible in provenance.  Matching blocks
        # alone would turn ``two`` versus ``too`` into a missing line.
        for tag, a_start, a_end, b_start, b_end in matcher.get_opcodes():
            if tag not in {"equal", "replace"}:
                continue
            count = min(a_end - a_start, b_end - b_start)
            for offset in range(count):
                row[a_start + offset] = (
                    b_start + offset,
                    lines[b_start + offset],
                )
        aligned.append(row)

    spans: list[ConsensusSpan] = []
    for idx, anchor_text in enumerate(anchor_lines):
        options: dict[str, list[tuple[str, str]]] = {}
        for provider_index, row in enumerate(aligned):
            value = row[idx] if idx < len(row) else None
            if value is None:
                continue
            provider = indexed[provider_index][0].provider
            options.setdefault(normalize_text(value[1]), []).append((provider, value[1]))
        if not options:
            continue
        norm, group = max(options.items(), key=lambda item: len(item[1]))
        providers = tuple(provider for provider, _ in group)
        # Preserve the provider spelling in provenance.  The normalized key is
        # useful for grouping, but exposing it would erase the exact disputed
        # lyric text (for example ``too`` versus ``two``).
        alternatives = tuple(
            sorted(
                {
                    text
                    for key, values in options.items()
                    if key and key != norm
                    for _, text in values
                }
            )
        )
        present = sum(1 for row in aligned if idx < len(row) and row[idx] is not None)
        disputed = len(options) > 1 or present != len(aligned)
        spans.append(
            ConsensusSpan(
                text=group[0][1] if norm else anchor_text,
                providers=providers,
                disputed=disputed,
                line_index=idx,
                alternatives=alternatives,
                state="uncertain" if disputed else "sung",
            )
        )
    return spans


def resolve_provider_consensus(
    candidates: Sequence[LyricsCandidate],
    *,
    title: str,
    artists: list[str],
    duration_ms: int | None = None,
    isrc: str | None = None,
    album: str | None = None,
    provider_recording_id: str | None = None,
    min_accept_score: int = 60,
) -> ProviderConsensus:
    """Select a candidate only after identity ranking and lyric consensus.

    This resolver never merges raw text from disagreeing providers. A selected
    provider remains the sole visible lyric source; consensus spans are limited
    to normalized alternatives and provenance.
    """
    ranked = rank_candidates(
        list(candidates),
        title=title,
        artists=artists,
        duration_ms=duration_ms,
        isrc=isrc,
        album=album,
        provider_recording_id=provider_recording_id,
        min_accept_score=min_accept_score,
    )
    accepted = [item for item in ranked if item.decision is CandidateDecision.ACCEPT]
    if not accepted:
        reason = "no candidate passed recording identity and version checks"
        return ProviderConsensus(None, tuple(ranked), (), "reject", reason)

    selected = accepted[0].candidate
    spans = build_line_consensus([item.candidate for item in accepted])
    if len(accepted) > 1 and len(accepted[0].candidate.artists) == 0:
        return ProviderConsensus(
            selected, tuple(ranked), tuple(spans), "review", "artist metadata incomplete"
        )
    disputed = sum(1 for span in spans if span.disputed)
    decision = "review" if disputed else "accept"
    reason = "provider lyric spans agree" if not disputed else f"{disputed} disputed lyric spans"
    return ProviderConsensus(selected, tuple(ranked), tuple(spans), decision, reason)


@dataclass(frozen=True)
class RecordingIdentityDecision:
    """Decision for a recording before any lyric alignment is attempted."""

    accepted: bool
    score: int
    reasons: tuple[str, ...]
    expected_duration_ms: int | None = None
    observed_duration_ms: int | None = None


def recording_identity_gate(
    *,
    title: str | None = None,
    artists: Iterable[str] = (),
    candidate_title: str | None = None,
    candidate_artists: Iterable[str] = (),
    expected_duration_ms: int | None = None,
    observed_duration_ms: int | None = None,
    expected_isrc: str | None = None,
    candidate_isrc: str | None = None,
    expected_version: Iterable[str] = (),
    candidate_version: Iterable[str] = (),
    tolerance_ms: int = 8000,
) -> RecordingIdentityDecision:
    """Reject clearly wrong recordings without pretending metadata is audio truth."""
    score = 0
    reasons: list[str] = []
    hard_reject = False
    if expected_isrc and candidate_isrc:
        if expected_isrc.casefold() == candidate_isrc.casefold():
            score += 100
            reasons.append("exact_isrc")
        else:
            score -= 100
            reasons.append("isrc_conflict")
            hard_reject = True
    if title and candidate_title:
        title_match = _title_match(title, candidate_title)
        if title_match == "exact":
            score += 30
            reasons.append("exact_title")
        elif title_match == "partial":
            # Search providers often put artist/collaborator labels around the
            # actual title. Accept that wrapper only when all expected title
            # tokens are present and the wrapper is bounded.
            score += 12
            reasons.append("partial_title")
        else:
            score -= 35
            reasons.append("title_conflict")
            hard_reject = True
    if artists and candidate_artists:
        overlap = _artist_overlap(artists, candidate_artists)
        if overlap >= 0.5:
            score += 30 if overlap == 1.0 else 12
            reasons.append("artist_match")
        else:
            score -= 35
            reasons.append("artist_conflict")
            hard_reject = True
    expected_tags = set(expected_version)
    candidate_tags = set(candidate_version)
    if candidate_tags and expected_tags != candidate_tags:
        score -= 60
        reasons.append("version_tags_conflict")
        hard_reject = True
    if expected_duration_ms and observed_duration_ms:
        delta = abs(expected_duration_ms - observed_duration_ms)
        allowed = max(tolerance_ms, int(expected_duration_ms * 0.05))
        if delta <= allowed:
            score += 40
            reasons.append("duration_within_tolerance")
        else:
            score -= 100
            reasons.append("duration_conflict")
            hard_reject = True
    return RecordingIdentityDecision(
        accepted=not hard_reject,
        score=score,
        reasons=tuple(reasons),
        expected_duration_ms=expected_duration_ms,
        observed_duration_ms=observed_duration_ms,
    )
