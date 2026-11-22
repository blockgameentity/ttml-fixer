"""Reconcile supplied lyrics against what the recording actually sings.

Forced alignment assumes the transcript and the audio contain the same words.
Lyrics found online routinely break that assumption: they include an outro that
the released mix fades before, repeat a chorus one extra time, or carry a verse
from the album version that the single dropped.

The aligner cannot refuse. Given words that are not sung, it must still place
them somewhere, and it places them badly, dragging neighbouring words with it.
On the song shipped with this repo the final 24 lyric words are never sung, and
they account for essentially all of the remaining alignment error.

This module detects that case by transcribing the audio and comparing it with
the lyrics. The comparison is a similarity-aware sequence alignment, so ASR
mishearing a word does not look like a missing line. Lyrics that no part of the
transcript supports are reported to the caller, which can then align only the
words that are really there.

The lyrics themselves are never rewritten. Words are marked, not deleted, so a
false positive costs a flag rather than a missing line of the song.

Verification semantics (R6.3): unchecked verification is never presented as
verified agreement, and ASR omission alone is **not** proof that a word is
unsung. Tokens the transcript does not support are preserved and labelled
``disputed`` (see :func:`verification_state_for` and
``Reconciliation.verification_states``); the explicit states survive into the
API models so downstream consumers can tell evidence from assumption.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

#: Similarity below which two words are considered different.
#: ASR on singing mishears freely ("Blood on my tattoos" for "Bite on my
#: tattoos"), so exact matching would flag half a song. Fuzzy matching keeps
#: the check focused on words with no acoustic support at all.
WORD_SIMILARITY = 0.75

#: Only a run of at least this many consecutive unmatched words is treated as
#: an unsung passage. Isolated mismatches are ASR errors, not missing lyrics;
#: a whole dropped line is several words long.
MIN_RUN = 4

#: Explicit verification states, mirroring ``models.VerificationState`` (R6.3).
VERIFICATION_STATES = (
    "unchecked",
    "verified_agreement",
    "probable_agreement",
    "disputed",
)


def verification_state_for(supported: bool, provenance: str) -> str:
    """Map reconciliation evidence to an explicit verification state (R6.3).

    * ``unchecked``: no usable verification evidence exists (no/unusable
      transcript). Never presented as verified agreement.
    * ``verified_agreement``: the transcript explicitly agrees with the token.
    * ``probable_agreement``: weak/fuzzy agreement evidence.
    * ``disputed``: the transcript omits or contradicts the token. ASR
      omission is not proof of being unsung: the token is preserved and its
      uncertainty labelled, never deleted or claimed verified either way.
    """
    if provenance == "unchecked":
        return "unchecked"
    if provenance == "exact_transcript_match":
        return "verified_agreement"
    if provenance == "near_transcript_match":
        return "probable_agreement"
    if provenance in {"short_uncertain_run", "unsung_run", "unsung"}:
        return "disputed"
    if provenance == "audio_supported":
        # An affirmative support assertion by the constructing caller.
        return "verified_agreement"
    # Unknown provenance: stay conservative in both directions.
    return "probable_agreement" if supported else "disputed"


def normalize(word: str) -> str:
    """Casefold, strip accents and punctuation, for comparison only."""
    folded = unicodedata.normalize("NFKD", word)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    folded = folded.lower().replace("\u2019", "'")
    return re.sub(r"[^a-z0-9']", "", folded)


@dataclass
class Reconciliation:
    """Which lyric words the audio supports, and which it does not."""

    words: list[str]
    supported: list[bool]
    unsung_runs: list[tuple[int, int]] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)
    #: Language Qwen detected from the same audio the transcript came from
    #: (R6.5: retained from the reconcile ASR pass, never a second pass).
    detected_language: str | None = None

    @property
    def unsung_count(self) -> int:
        return sum(1 for s in self.supported if not s)

    @property
    def supported_words(self) -> list[str]:
        return [w for w, s in zip(self.words, self.supported, strict=True) if s]

    @property
    def verification_states(self) -> list[str]:
        """Explicit verification state for each original lyric token (R6.3).

        Distinct from :attr:`token_states`: a token can be presented as
        ``unsung`` while its verification state is ``disputed``, because ASR
        omission is not proof of being unsung.
        """
        return [
            verification_state_for(supported, provenance)
            for supported, provenance in zip(self.supported, self.provenance, strict=True)
        ]

    @property
    def token_states(self) -> list[str]:
        """Canonical state for each original lyric token.

        Exact matches are sung. Near or short uncertain matches remain visible
        but are explicitly uncertain. Long unsupported runs are unsung.
        """
        states: list[str] = []
        for supported, provenance in zip(self.supported, self.provenance, strict=True):
            if not supported:
                states.append("unsung")
            elif provenance == "exact_transcript_match":
                states.append("sung")
            elif provenance in {"near_transcript_match", "short_uncertain_run", "unchecked"}:
                states.append("uncertain")
            else:
                states.append("probably_sung")
        return states

    def describe(self) -> str:
        if not self.unsung_runs:
            return "every lyric word is supported by the audio"
        parts = [
            f"{start}-{end} ({' '.join(self.words[start:end])[:60]})"
            for start, end in self.unsung_runs
        ]
        return f"{self.unsung_count} unsung words in runs: " + "; ".join(parts)

    def __post_init__(self) -> None:
        if len(self.words) != len(self.supported):
            raise ValueError("reconciliation words and support flags must have equal length")
        if not self.provenance:
            self.provenance = ["audio_supported" if s else "unsung" for s in self.supported]
        if len(self.provenance) != len(self.words):
            raise ValueError("reconciliation provenance must match lyric word count")


def _similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= WORD_SIMILARITY


def reconcile(
    lyrics_words: list[str],
    transcript: str,
    *,
    detected_language: str | None = None,
) -> Reconciliation:
    """Mark lyric words that the transcript does not support.

    Args:
        lyrics_words: The lyric words, in order, as the user supplied them.
        transcript: What ASR heard in the audio.
        detected_language: Language detected from the same ASR pass (R6.5),
            carried through so callers never need a second transcription.

    Returns:
        A :class:`Reconciliation` marking each lyric word as supported or not.
        When the transcript is unusable, every word is marked supported and
        ``unchecked``, so an ASR failure can never cause lyrics to be dropped
        or masquerade as verified agreement.
    """
    heard = [normalize(w) for w in transcript.split()]
    heard = [w for w in heard if w]
    if not heard or not lyrics_words:
        return Reconciliation(
            lyrics_words,
            [True] * len(lyrics_words),
            provenance=["unchecked" for _ in lyrics_words],
            detected_language=detected_language,
        )

    wanted = [normalize(w) for w in lyrics_words]

    # Longest-common-subsequence matching over normalised words. Using an
    # explicit matcher rather than a greedy scan means a repeated chorus lines
    # up with the right repetition instead of the first one.
    matcher = difflib.SequenceMatcher(None, wanted, heard, autojunk=False)
    supported = [False] * len(wanted)
    provenance = ["unsupported" for _ in wanted]
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            supported[block.a + k] = True
            provenance[block.a + k] = "exact_transcript_match"

    # Second pass: a word that is missing from the LCS may still have been
    # heard slightly differently right where it was expected. Rescue those, so
    # only words with no acoustic support at all stay unsupported.
    _rescue_near_matches(wanted, heard, supported, provenance, matcher)

    runs = _runs_of_unsupported(supported)
    # Short runs are ASR noise; keep only the substantial ones.
    real_runs = [(a, b) for a, b in runs if b - a >= MIN_RUN]
    for start, end in runs:
        if end - start < MIN_RUN:
            for i in range(start, end):
                supported[i] = True
                provenance[i] = "short_uncertain_run"

    for start, end in real_runs:
        for i in range(start, end):
            provenance[i] = "unsung_run"

    return Reconciliation(
        lyrics_words,
        supported,
        real_runs,
        provenance,
        detected_language=detected_language,
    )


def reconcile_lattice(tokens, transcript: str, *, detected_language: str | None = None):
    """Apply reconciliation states to canonical display tokens.

    The original token text and pronunciation alternatives are untouched. This
    helper is deliberately conservative and never removes provider text.
    """
    from .lyric_lattice import LyricToken

    words = [token.display for token in tokens]
    result = reconcile(words, transcript, detected_language=detected_language)
    states = result.token_states
    out: list[LyricToken] = []
    for token, state in zip(tokens, states, strict=True):
        out.append(
            LyricToken(
                display=token.display,
                normalized=token.normalized,
                paths=list(token.paths),
                state=state,
                source=token.source,
                selected_path=token.selected_path,
                vocal_layer=token.vocal_layer,
                kind=token.kind,
                provider=token.provider,
            )
        )
    return out, result


def _rescue_near_matches(
    wanted: list[str],
    heard: list[str],
    supported: list[bool],
    provenance: list[str],
    matcher: difflib.SequenceMatcher,
) -> None:
    """Mark unmatched words that resemble a nearby transcript word."""
    # Map each matched lyric index to its transcript index, so an unmatched
    # word can be compared against the transcript at the position it should
    # occupy rather than against the whole song.
    anchor: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            anchor[block.a + k] = block.b + k

    for i, ok in enumerate(supported):
        if ok:
            continue
        before = max((j for j in anchor if j < i), default=None)
        after = min((j for j in anchor if j > i), default=None)
        lo = anchor[before] + 1 if before is not None else 0
        hi = anchor[after] if after is not None else len(heard)
        # Allow a little slack: ASR may insert or drop a filler word.
        lo = max(0, lo - 2)
        hi = min(len(heard), hi + 2)
        if any(_similar(wanted[i], heard[j]) for j in range(lo, hi)):
            supported[i] = True
            provenance[i] = "near_transcript_match"


def _runs_of_unsupported(supported: list[bool]) -> list[tuple[int, int]]:
    runs = []
    start = None
    for i, ok in enumerate(supported):
        if not ok and start is None:
            start = i
        elif ok and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(supported)))
    return runs


def redistribute(
    timings: list[dict],
    reconciliation: Reconciliation,
) -> list[dict]:
    """Reinsert unsung words around the timings of the words that were aligned.

    ``timings`` holds one entry per *supported* word. Unsung words still need a
    place in the output, since dropping them would silently rewrite the user's
    lyrics.

    Placement is intentionally distinct from real timings so a player cannot
    mistake it for alignment:

    * A trailing run of unsung words is laid end-to-end in the silence after the
      last sung word, each short (200 ms) and with an ``unsung`` flag, so it
      reads as a faded tail rather than genuine sync.
    * A leading run sits before the first sung word with the same spacing.
    * A run in the middle, between two sung regions, keeps the previous
      behaviour of spreading across the gap so no sung word is displaced.

    Returns:
        One timing per word in ``reconciliation.words``, in the original order.

    Evidence labelling (R6.3/R6.4): every row carries an explicit
    ``verification_state`` (never verified-by-omission — unsupported tokens
    are ``disputed``). The synthesized placements are marked
    ``synthetic``/``non_acoustic`` so trusted-cache rules can refuse them, and
    each row's ``token_state`` comes from the canonical
    :attr:`Reconciliation.token_states` mapping.
    """
    supported_idx = [i for i, s in enumerate(reconciliation.supported) if s]
    if len(timings) != len(supported_idx):
        logger.warning(
            "Cannot redistribute: %d timings for %d supported words.",
            len(timings),
            len(supported_idx),
        )
        return timings

    by_index = dict(zip(supported_idx, timings, strict=True))
    total = len(reconciliation.words)
    out: list[dict] = []
    states = reconciliation.token_states
    verifications = reconciliation.verification_states

    UNSUNG_MS = 200
    for i, word in enumerate(reconciliation.words):
        if i in by_index:
            source = reconciliation.provenance[i]
            out.append(
                {
                    **by_index[i],
                    "word": word,
                    "token_state": states[i],
                    "provenance": source,
                    "verification_state": verifications[i],
                }
            )
            continue

        prev = max((j for j in by_index if j < i), default=-1)
        nxt = min((j for j in by_index if j > i), default=-1)
        if prev < 0 and nxt < 0:
            # Impossible in practice (we have at least one supported word),
            # but guard so an all-unsung list still emits something.
            start = int(i * UNSUNG_MS)
        elif prev < 0:
            # Leading unsung run: march back from the first sung word.
            start = max(0, by_index[nxt]["start_ms"] - (nxt - i) * UNSUNG_MS)
        elif nxt < 0:
            # Trailing unsung run: lay each word end-to-end in the fade.
            start = int(out[-1]["end_ms"] if out else by_index[prev]["end_ms"])
        else:
            # Middle run: spread across the gap so no sung word moves.
            span = by_index[nxt]["start_ms"] - by_index[prev]["end_ms"]
            step = span / max(1, nxt - prev)
            start = int(by_index[prev]["end_ms"] + (i - prev) * step)
        out.append(
            {
                "word": word,
                "start_ms": start,
                "end_ms": start + UNSUNG_MS,
                "unsung": True,
                "is_sung": False,
                "token_state": "unsung",
                "provenance": reconciliation.provenance[i] if i < len(reconciliation.provenance) else "unsung",
                "uncertainty_ms": float(UNSUNG_MS),
                # ASR omission is not proof of being unsung: the token stays,
                # disputed and uncertain, and its placement is not evidence.
                "verification_state": verifications[i] if i < len(verifications) else "disputed",
                "synthetic": True,
                "non_acoustic": True,
            }
        )

    assert len(out) == total
    return out
