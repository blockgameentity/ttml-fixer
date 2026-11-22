"""Pydantic data models shared by the API routes and the processing pipeline.

These were accidentally missing from the repository; without them the app
cannot import. The shapes mirror what the frontend's API client expects and
what the pipeline produces (see ``frontend/src/lib/api.ts``).

Schema evolution is additive-only and explicitly versioned:

* v1: the original fields (word/timing, token state, provenance evidence).
* v2 (R6.3/R6.4): explicit evidence fields — ``WordTiming.verification_state``,
  ``WordTiming.synthetic``, ``WordTiming.non_acoustic`` (serialized only when
  asserted, so pre-v2 payloads dump byte-identically), plus
  ``ProcessingResult.verification``/``non_acoustic``/``layer_rendering`` and
  the ``schema_version`` marker.  Old payloads remain valid under the new
  schema; no field was renamed, removed, or retyped.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Version of the serialized result payload (see module docstring).
SCHEMA_VERSION = 2


class VerificationState(str, Enum):
    """Explicit lyric-verification state (R6.3).

    ASR omission alone is *not* proof that a word is unsung, so tokens the
    transcript failed to support are kept and labelled ``DISPUTED`` rather
    than deleted or silently claimed as verified.  ``UNCHECKED`` means no
    usable verification evidence exists at all (e.g. no transcript), which is
    deliberately distinct from ``VERIFIED_AGREEMENT``.
    """

    #: Verification did not run or produced no usable evidence.
    UNCHECKED = "unchecked"
    #: The transcript explicitly agrees with the lyric token.
    VERIFIED_AGREEMENT = "verified_agreement"
    #: The transcript weakly agrees (near match / fuzzy evidence).
    PROBABLE_AGREEMENT = "probable_agreement"
    #: The transcript omits or contradicts the token; the token is preserved
    #: and labelled uncertain — omission is not proof of being unsung.
    DISPUTED = "disputed"


class TokenState(str, Enum):
    SUNG = "sung"
    PROBABLY_SUNG = "probably_sung"
    UNCERTAIN = "uncertain"
    UNSUNG = "unsung"
    PROVIDER_ONLY = "provider_only"
    ASR_ONLY = "asr_only"


class VocalLayer(str, Enum):
    """Evidence label for who sings a token.

    These are annotations only.  The rendered TTML is single-layer (see
    ``ProcessingResult.layer_rendering``); the model layer does **not** claim
    duet or multi-layer rendering support.
    """

    LEAD = "lead"
    BACKING = "backing"
    VOCALIST_A = "vocalist_a"
    VOCALIST_B = "vocalist_b"
    ENSEMBLE = "ensemble"
    UNKNOWN = "unknown"


class ProcessingStatus(str, Enum):
    """Lifecycle of a processing job."""

    PENDING = "pending"
    DOWNLOADING = "downloading"
    TRANSCRIBING = "transcribing"
    ALIGNING = "aligning"
    FORMATTING = "formatting"
    COMPLETED = "completed"
    FAILED = "failed"


class WordTiming(BaseModel):
    """A single word with its aligned time span, in milliseconds.

    Unknown per-word keys are retained instead of silently dropped. The
    pipeline builds these rows from aligner/reconciliation output that carries
    uncertainty and provenance evidence (``provenance``, ``unsung``,
    ``source_line_*``, ...) beyond this schema; erasing them at the API model
    would lose the evidence the result must preserve. Retention is additive and
    backward compatible: known fields are unchanged and old payloads validate
    identically, while previously dropped keys now round-trip through
    serialization and cache hydration.
    """

    model_config = ConfigDict(extra="allow")

    word: str
    start_ms: int
    end_ms: int
    # Acoustic truth and provenance remain separate from presentation policy.
    confidence: float | None = None
    uncertainty_ms: float | None = None
    source_experts: list[str] = Field(default_factory=list)
    was_snapped: bool = False
    was_clamped: bool = False
    is_sung: bool | None = None
    token_state: str = Field(default="sung")
    vocalist_or_layer: str | None = None
    vocal_layer: str | None = None
    provider_provenance: str | None = None
    pronunciation_path: str | None = None
    pronunciation_kind: str | None = None
    pronunciation_tokens: list[str] = Field(default_factory=list)
    # Explicit evidence fields (R6.3/R6.4). They serialize only when asserted
    # so pre-v2 payloads dump exactly as before; ``None`` means "not asserted"
    # and is distinct from any claim of verified/acoustic evidence.
    verification_state: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    synthetic: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    non_acoustic: bool | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _validate_identity_fields(self):
        valid_states = {state.value for state in TokenState}
        valid_verifications = {state.value for state in VerificationState}
        if self.verification_state is not None and self.verification_state not in valid_verifications:
            raise ValueError(f"unknown verification state: {self.verification_state}")
        valid_layers = {layer.value for layer in VocalLayer}
        if self.token_state not in valid_states:
            raise ValueError(f"unknown token state: {self.token_state}")
        if self.vocalist_or_layer not in valid_layers and self.vocalist_or_layer is not None:
            raise ValueError(f"unknown vocal layer: {self.vocalist_or_layer}")
        if self.vocal_layer not in valid_layers and self.vocal_layer is not None:
            raise ValueError(f"unknown vocal layer: {self.vocal_layer}")
        if self.vocal_layer is None:
            self.vocal_layer = self.vocalist_or_layer
        if self.vocalist_or_layer is None:
            self.vocalist_or_layer = self.vocal_layer
        return self


class TrackContext(BaseModel):
    """Optional deterministic identity context supplied by a client.

    These fields are for recording lookup, version rejection, cache keys, and
    diagnostics. They are deliberately not audio features and must not be fed
    into an ML model.
    """

    model_config = ConfigDict(populate_by_name=True)

    spotify_uri: str | None = Field(default=None, alias="spotifyUri")
    spotify_id: str | None = Field(default=None, alias="spotifyId")
    title: str | None = None
    artists: list[str] = Field(default_factory=list)
    album: str | None = None
    album_artist: str | None = Field(default=None, alias="albumArtist")
    duration_ms: int | None = Field(default=None, alias="durationMs")
    disc_number: int | None = Field(default=None, alias="discNumber")
    track_number: int | None = Field(default=None, alias="trackNumber")
    isrc: str | None = None
    provider_recording_id: str | None = Field(default=None, alias="providerRecordingId")
    version_tags: list[str] = Field(default_factory=list, alias="versionTags")
    explicit: bool | None = None
    lyrics_level: str | None = Field(default=None, alias="lyricsLevel")
    locale: str | None = None
    # Presentation metadata is kept separate from acoustic/model inputs.
    source_lines: list[dict] = Field(default_factory=list, alias="sourceLines")
    client_playback_offset_ms: int = Field(default=0, alias="clientPlaybackOffsetMs")


class ProcessingResult(BaseModel):
    """State and outcome of a processing job."""

    model_config = ConfigDict(extra="ignore")

    id: str
    status: ProcessingStatus
    ttml_content: str | None = None
    words: list[WordTiming] = Field(default_factory=list)
    error: str | None = None
    #: Stages that fell back to a heuristic instead of their real model.
    degraded: list[str] = Field(default_factory=list)
    #: Human-readable notes about the input (e.g. unsung lyric words).
    notes: list[str] = Field(default_factory=list)
    #: Per-stage wall-clock timings in milliseconds, e.g. {"decode": 812}.
    timings_ms: dict[str, int] = Field(default_factory=dict)
    provenance: dict = Field(default_factory=dict)
    confidence: dict = Field(default_factory=dict)
    recording_identity: dict = Field(default_factory=dict)
    client_playback_offset_ms: int = 0
    #: Counts of per-word :attr:`WordTiming.verification_state` values plus
    #: ``not_asserted``/``total``. Derived automatically when not supplied so
    #: explicit verification evidence survives into every serialized result.
    verification: dict = Field(default_factory=dict)
    #: ``True`` when no acoustic evidence backs the timings (mock runs,
    #: interpolation, even spacing). Trusted-cache rules (R5) must refuse to
    #: promote such results; ``None`` means "not asserted".
    non_acoustic: bool | None = None
    #: The rendered TTML carries a single lyric layer. Vocal-layer labels on
    #: words are evidence annotations only; the service does not claim duet or
    #: multi-layer rendering support.
    layer_rendering: Literal["single"] = "single"
    #: Explicit schema version of this payload (additive evolution only).
    schema_version: int = SCHEMA_VERSION

    @model_validator(mode="after")
    def _derive_verification_summary(self):
        if not self.verification and self.words:
            self.verification = verification_summary(self.words)
        return self


def verification_summary(words: list[WordTiming]) -> dict:
    """Summarize explicit per-word verification states (R6.3).

    Words that never asserted a state are counted as ``not_asserted`` rather
    than being silently folded into any verified category.
    """
    counts = {state.value: 0 for state in VerificationState}
    counts["not_asserted"] = 0
    for word in words:
        state = word.verification_state
        if state is None:
            counts["not_asserted"] += 1
        elif state in counts:
            counts[state] += 1
    counts["total"] = len(words)
    return counts


class UploadResponse(BaseModel):
    """Acknowledgment returned when a job is accepted."""

    id: str
    message: str
