"""Qwen3-ForcedAligner-0.6B word alignment service.

Aligns transcript text to audio at word level, producing per-word timestamps.

Uses the official ``qwen-asr`` package rather than raw ``transformers``. The
published checkpoint stores its tensors under a ``thinker.*`` prefix, which
``AutoModelForSpeechSeq2Seq`` does not understand: every weight loads as
UNEXPECTED, every parameter is randomly initialised, and the resulting
"alignment" is noise. ``qwen_asr.Qwen3ForcedAligner`` loads the checkpoint
correctly and exposes a real non-autoregressive forced-alignment head.

Set TTML_FIXER_MOCK_MODELS=true to use mock implementations without downloading models.
"""

import contextlib
import difflib
import logging
import math
import re
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from qwen_asr import Qwen3ForcedAligner
    from qwen_asr.inference.utils import AudioLike

    from .audio import AudioJobArtifacts
    from .separator import PreSeparatedAudio

from ..constants import ALIGN_FALLBACK_LANGUAGE as DEFAULT_LANGUAGE
from ..constants import ALIGN_MAX_SECONDS as MAX_ALIGN_SECONDS
from ..constants import ALIGN_REFINE_WINDOW_PAD_MS as REFINE_WINDOW_PAD_MS
from ..constants import ALIGN_REFINE_WINDOW_WORDS as REFINE_WINDOW_WORDS
from ..constants import ALIGN_REFINE_WINDOWS as REFINE_WINDOWS
from ..constants import ALIGNER_MODEL_ID as DEFAULT_MODEL_ID
from ..constants import (
    MIN_WORD_MS,
    MOCK_MODE,
    align_batch_max_seconds,
    align_batch_max_segments,
    beat_max_shift_ms,
    beat_prior_strength,
    beat_refinement_enabled,
    boundary_refinement_enabled,
    keep_models_loaded,
)
from . import gpu_guard
from .batch_planner import (
    BatchItem,
    BatchLimits,
    is_resource_failure,
    plan_batches,
)
from .model_runtime import is_cuda_oom, resolve_model_device

logger = logging.getLogger(__name__)

# Provider line timestamps describe a lyric line window, not the exact onset and
# offset of its first and last word. Keep them useful for coarse correction, but
# never allow a provider response to stretch a word across a long silence.
PROVIDER_LINE_ANCHOR_WEIGHT = 0.35
PROVIDER_LINE_ANCHOR_MAX_SHIFT_MS = 250

SUPPORTED_ALIGNMENT_LANGUAGES = {
    "Chinese",
    "English",
    "Cantonese",
    "French",
    "German",
    "Italian",
    "Japanese",
    "Korean",
    "Portuguese",
    "Russian",
    "Spanish",
}


class VocalSeparationError(RuntimeError):
    """Raised when alignment cannot obtain an isolated vocal stem."""


class AlignmentError(RuntimeError):
    """Base class for explicit, typed alignment failures (R6.2).

    Alignment never converts an irrecoverable acoustic failure into a hidden
    synthetic success; it raises one of these instead.
    """


class EmptyAlignmentError(AlignmentError):
    """The aligner produced no usable acoustic tokens for the transcript."""


class LongAudioMappingError(AlignmentError):
    """Long audio cannot be divided without trustworthy lyric-index anchors."""

    def __init__(self, message: str, *, partial_timings: list[dict] | None = None):
        self.partial_timings = list(partial_timings or [])
        super().__init__(message)


class LongAudioChunkError(AlignmentError):
    """A bounded long-audio model call failed after any completed chunks."""

    def __init__(self, message: str, *, partial_timings: list[dict] | None = None):
        self.partial_timings = list(partial_timings or [])
        super().__init__(message)


_ALIGNMENT_LANGUAGE_ALIASES = {
    "zh": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "fr": "French",
    "french": "French",
    "de": "German",
    "german": "German",
    "it": "Italian",
    "italian": "Italian",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "ru": "Russian",
    "russian": "Russian",
    "es": "Spanish",
    "spanish": "Spanish",
}


def resolve_alignment_language(detected_language: str | None) -> str:
    """Map Qwen ASR's detected label to a forced-aligner language.

    Qwen3-ASR recognizes more languages than Qwen3-ForcedAligner. Raising for
    an unsupported detected language is safer than silently forcing English,
    and lets the pipeline mark alignment as degraded and use its fallback.
    """
    requested = detected_language or DEFAULT_LANGUAGE
    candidates = [part.strip() for part in str(requested).split(",") if part.strip()]
    for candidate in candidates:
        normalized = _ALIGNMENT_LANGUAGE_ALIASES.get(candidate.casefold())
        if normalized:
            if len(candidates) > 1:
                logger.info(
                    "ASR detected a multilingual song (%s); using %s for forced alignment.",
                    requested,
                    normalized,
                )
            return normalized
    supported = ", ".join(sorted(SUPPORTED_ALIGNMENT_LANGUAGES))
    raise ValueError(
        f"Qwen3-ForcedAligner does not support detected language {requested!r}; "
        f"supported languages: {supported}"
    )


def merge_provenance(existing: object, extra: dict) -> dict:
    """Merge provenance additively; prior evidence is never dropped (R6.4)."""
    if isinstance(existing, dict):
        merged = dict(existing)
    elif existing is None:
        merged = {}
    else:
        merged = {"prior": existing}
    for key, value in extra.items():
        if key in merged and merged[key] != value:
            merged[key] = {"prior": merged[key], "updated": value}
        else:
            merged[key] = value
    return merged


def synthetic_timing_row(
    word: str,
    start_ms: int,
    end_ms: int,
    *,
    source: str = "even_spacing_fallback",
    provenance: dict | None = None,
) -> dict:
    """Build an explicitly non-acoustic, degraded timing row (R6.1/R6.4).

    Every timing produced without acoustic evidence (even spacing, supplied-
    window interpolation, mock output, unmapped tokens) must carry these
    markers so it can never be presented as genuine alignment and so the
    cache (R5) can refuse to trust it.
    """
    start = int(start_ms)
    end = max(start, int(end_ms))
    return {
        "word": word,
        "start_ms": start,
        "end_ms": end,
        "synthetic": True,
        "non_acoustic": True,
        "is_sung": None,
        "token_state": "uncertain",
        "uncertainty_ms": float(max(end - start, 1)),
        "source_experts": [source],
        "provenance": merge_provenance(
            {"timing_source": source, "non_acoustic": True, "degraded": True},
            provenance or {},
        ),
    }


def evenly_distribute(
    words: list[str],
    total_ms: int,
    start_ms: int = 0,
) -> list[dict]:
    """Spread words evenly across a time span.

    This is the last-resort fallback used when real alignment is unavailable.
    It is deliberately a separate, named function so that callers (and tests)
    can tell synthetic timings apart from genuine ones. Every returned row is
    explicitly labelled non-acoustic/degraded (``synthetic``/``non_acoustic``
    plus provenance): evenly spread timings must never be presented as
    genuine alignment (R6.1/R6.2/R6.4).
    """
    if not words:
        return []
    span = max(0, total_ms - start_ms)
    segment = span / len(words)
    results = []
    for i, word in enumerate(words):
        s = int(start_ms + i * segment)
        e = int(start_ms + (i + 1) * segment) if i < len(words) - 1 else total_ms
        results.append(synthetic_timing_row(word, s, max(s, e), source="even_spacing_fallback"))
    return results


# ---------------------------------------------------------------------------
# Explicit model-token -> display-token mapping (R6.1)
# ---------------------------------------------------------------------------
# Count-only reconciliation is banned: equal counts do not prove equal words,
# and unequal counts must not silently become hidden even-spacing. These
# helpers build an explicit, deterministic mapping between the aligner's
# model/subword tokens and the display tokens, preserving original spelling,
# punctuation, order, and repeated-token identity. Display tokens without
# acoustic support keep explicitly non-acoustic rows, so partial mappings
# retain uncertainty instead of claiming genuine alignment (R6.2/R6.4).


def _normalize_mapping_token(word: object) -> str:
    """Comparison-only normalisation for token mapping.

    Never rewrites emitted display text: accents are folded and punctuation
    dropped only in the private comparison form, so Unicode display spelling
    survives verbatim.
    """
    folded = unicodedata.normalize("NFKD", str(word))
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return re.sub(r"[^\w]+", "", folded.casefold(), flags=re.UNICODE)


def _lexical_status(display_word: object, model_word: object) -> str:
    """How well one display token matches one model token lexically."""
    if str(display_word) == str(model_word):
        return "exact"
    display_norm = _normalize_mapping_token(display_word)
    model_norm = _normalize_mapping_token(model_word)
    if not display_norm or not model_norm:
        return "unverifiable"
    return "normalized_match" if display_norm == model_norm else "mismatch"


def _usable_row_span(row: dict) -> tuple[int, int] | None:
    """Return a finite ordered (start, end) span, or None when unusable."""
    try:
        start_raw = row.get("start_ms")
        end_raw = row.get("end_ms")
        if start_raw is None or end_raw is None:
            return None
        start = float(start_raw)
        end = float(end_raw)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    return int(min(start, end)), int(max(start, end))


def _row_span_hint(row: dict) -> float:
    """A conservative uncertainty hint derived from a row's own span."""
    span = _usable_row_span(row)
    if span is None:
        return 1.0
    return float(max(span[1] - span[0], 1))


def _tile_span(lo: int, hi: int, count: int) -> list[tuple[int, int]]:
    """Deterministic contiguous tiling of ``[lo, hi]`` into ``count`` slots."""
    if count <= 0:
        return []
    width = max(0, hi - lo)
    return [(lo + width * i // count, lo + width * (i + 1) // count) for i in range(count)]


def _map_model_rows_to_words(
    timings: list[dict],
    words: list[str],
    total_ms: int,
) -> list[dict]:
    """Map aligner model/subword rows onto display tokens explicitly (R6.1).

    Deterministic character-level correspondence between normalised model
    tokens and display tokens handles merged model tokens (one model token
    covering several display words), split model tokens (several subwords for
    one display word), Unicode/contractions via comparison-only normalisation,
    and repeated tokens positionally. Mapped rows keep the model evidence
    (confidence, uncertainty, experts, provenance). Display tokens without any
    acoustic support receive explicitly non-acoustic rows placed in the gaps of
    the aligned span, so a partial mapping retains uncertainty (R6.2/R6.4).
    """
    model_norms = [_normalize_mapping_token(t.get("word", "")) for t in timings]
    display_norms = [_normalize_mapping_token(w) for w in words]

    def char_spans(norms: list[str]) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        offset = 0
        for norm in norms:
            spans.append((offset, offset + len(norm)))
            offset += len(norm)
        return spans

    model_spans = char_spans(model_norms)
    display_spans = char_spans(display_norms)
    matcher = difflib.SequenceMatcher(
        None, "".join(model_norms), "".join(display_norms), autojunk=False
    )
    display_to_models: list[list[int]] = [[] for _ in words]
    model_to_displays: list[list[int]] = [[] for _ in timings]
    matched_chars: dict[tuple[int, int], int] = {}
    for block in matcher.get_matching_blocks():
        if block.size <= 0:
            continue
        m0, d0 = block.a, block.b
        m_end, d_end = m0 + block.size, d0 + block.size
        m_tokens = [m for m, (s, e) in enumerate(model_spans) if s < m_end and e > m0]
        d_tokens = [d for d, (s, e) in enumerate(display_spans) if s < d_end and e > d0]
        for m in m_tokens:
            ms, me = model_spans[m]
            for d in d_tokens:
                ds, de = display_spans[d]
                m_lo, m_hi = max(ms, m0) - m0, min(me, m_end) - m0
                d_lo, d_hi = max(ds, d0) - d0, min(de, d_end) - d0
                overlap = min(m_hi, d_hi) - max(m_lo, d_lo)
                if overlap > 0:
                    if m not in display_to_models[d]:
                        display_to_models[d].append(m)
                    if d not in model_to_displays[m]:
                        model_to_displays[m].append(d)
                    matched_chars[(m, d)] = matched_chars.get((m, d), 0) + overlap

    spans: list[tuple[int, int] | None] = [_usable_row_span(row) for row in timings]
    usable = [span for span in spans if span is not None]
    if not usable:
        raise EmptyAlignmentError(
            f"aligner returned {len(timings)} tokens but none has a usable "
            f"acoustic span for {len(words)} display tokens"
        )
    win_lo = max(0, min(lo for lo, _ in usable))
    win_hi = max(win_lo, max(hi for _, hi in usable))

    split_cache: dict[int, dict[int, tuple[int, int]]] = {}

    def split_span(m: int) -> dict[int, tuple[int, int]]:
        """Divide model token ``m``'s span among its linked display tokens.

        Division is proportional to matched characters and strictly ordered,
        so shared model tokens cannot emit overlapping or reversed sub-spans.
        """
        if m in split_cache:
            return split_cache[m]
        span = spans[m]
        if span is None:  # pragma: no cover - defensive: callers pass usable spans
            raise AlignmentError("model token has no usable acoustic span")
        lo, hi = span
        linked = sorted(model_to_displays[m])
        weights = [max(1, matched_chars.get((m, d2), 0)) for d2 in linked]
        total_w = sum(weights)
        out: dict[int, tuple[int, int]] = {}
        before = 0
        for d2, weight in zip(linked, weights, strict=True):
            start = lo + (hi - lo) * before // total_w
            end = lo + (hi - lo) * (before + weight) // total_w
            out[d2] = (start, end)
            before += weight
        split_cache[m] = out
        return out

    resolved: list[dict | None] = []
    for d, word in enumerate(words):
        linked = sorted(m for m in display_to_models[d] if spans[m] is not None)
        if not linked:
            resolved.append(None)
            continue
        subspans = [split_span(m)[d] for m in linked]
        start = min(s for s, _ in subspans)
        end = max(e for _, e in subspans)
        subdivided = any(len(model_to_displays[m]) > 1 for m in linked)
        base = dict(timings[linked[0]])
        acoustic_bounds = [span for span in (spans[m] for m in linked) if span is not None]
        acoustic_lo = min(bound[0] for bound in acoustic_bounds)
        acoustic_hi = max(bound[1] for bound in acoustic_bounds)
        kind = (
            "merged_model_token"
            if len(linked) == 1 and subdivided
            else "mixed_merge_split"
            if len(linked) > 1 and subdivided
            else "model_subtokens"
            if len(linked) > 1
            else "one_to_one"
        )
        mapping = {
            "display_index": d,
            "model_token_indices": linked,
            "model_tokens": [timings[m].get("word") for m in linked],
            "kind": kind,
            "synthetic_boundaries": subdivided,
            "lexical": (
                "match"
                if "".join(model_norms[m] for m in linked) == display_norms[d]
                else "partial"
            ),
        }
        row = dict(base)
        row["word"] = word
        row["start_ms"] = start
        row["end_ms"] = end
        row["token_mapping"] = mapping
        row["provenance"] = merge_provenance(base.get("provenance"), {"token_mapping": mapping})
        if not subdivided:
            row.setdefault("source_experts", ["forced_aligner"])
            if mapping["lexical"] != "match":
                # Same count does not mean the same words: keep the timings
                # but retain explicit uncertainty (R6.1).
                row.setdefault("token_state", "uncertain")
                row.setdefault("uncertainty_ms", float(max(end - start, 1)))
        else:
            # Merged model tokens need a synthetic subdivision of the
            # acoustic span; label it so it is never presented as genuine
            # boundary evidence (R6.1/R6.4).
            row["synthetic"] = True
            row["non_acoustic"] = True
            row.setdefault("token_state", "uncertain")
            row.setdefault("is_sung", None)
            row.setdefault("uncertainty_ms", float(max(end - start, 1)))
            experts = list(base.get("source_experts") or [])
            experts.append("token_subdivision")
            row["source_experts"] = experts
            row["provenance"] = merge_provenance(
                row["provenance"],
                {
                    "synthetic_scope": "boundaries_within_model_token",
                    "acoustic_span_ms": [acoustic_lo, acoustic_hi],
                },
            )
        resolved.append(row)

    def unmapped_row(word: str, start: int, end: int, index: int) -> dict:
        mapping = {
            "display_index": index,
            "model_token_indices": [],
            "model_tokens": [],
            "kind": "unmapped",
        }
        row = synthetic_timing_row(
            word,
            start,
            end,
            source="token_mapping_interpolation",
            provenance={"token_mapping": mapping},
        )
        row["token_mapping"] = mapping
        return row

    # Place unmapped display tokens in the gaps of the aligned span, always
    # with explicit non-acoustic labels (never hidden even-spacing).
    placed: list[dict | None] = list(resolved)
    mapped_idx = [d for d, row in enumerate(resolved) if row is not None]
    if not mapped_idx:
        # No acoustic evidence for any token: the whole span is interpolation.
        slots = _tile_span(win_lo, win_hi, len(words))
        return [
            unmapped_row(word, start, end, d)
            for d, (word, (start, end)) in enumerate(zip(words, slots, strict=True))
        ]

    d = 0
    while d < len(words):
        if placed[d] is not None:
            d += 1
            continue
        run_start = d
        while d < len(words) and placed[d] is None:
            d += 1
        run_end = d
        prev_row = placed[run_start - 1] if run_start else None
        next_row = placed[run_end] if run_end < len(words) else None
        gap_lo = win_lo if prev_row is None else int(prev_row["end_ms"])
        gap_hi = win_hi if next_row is None else int(next_row["start_ms"])
        slots = _tile_span(gap_lo, gap_hi, run_end - run_start)
        for offset, (word, (start, end)) in enumerate(
            zip(words[run_start:run_end], slots, strict=True)
        ):
            placed[run_start + offset] = unmapped_row(word, start, end, run_start + offset)

    # Final order/bounds pass (R6.6): spans must be non-reversed, monotonic,
    # and inside the aligned span. Corrections are recorded, never silent.
    rows: list[dict] = []
    prev_end: int | None = None
    for row in placed:
        if row is None:  # pragma: no cover - defensive: placement fills every slot
            raise AlignmentError("token mapping left a display token unplaced")
        start, end = int(row["start_ms"]), int(row["end_ms"])
        corrections: list[str] = []
        if end < start:
            start, end = end, start
            corrections.append("reversed_span")
        if prev_end is not None and start < prev_end:
            start = prev_end
            end = max(end, start)
            corrections.append("monotonic_clamp")
        start = min(start, win_hi)
        end = min(end, win_hi)
        if end < start:
            end = start
        if corrections:
            row["was_clamped"] = True
            row["provenance"] = merge_provenance(
                row.get("provenance"),
                {
                    "boundary_correction": {
                        "kinds": corrections,
                        "to_ms": [start, end],
                    }
                },
            )
        row["start_ms"] = start
        row["end_ms"] = end
        prev_end = end
        rows.append(row)
    return rows


def _audio_array(audio) -> np.ndarray:
    """Return a mono float32 numpy view for numpy or torch audio inputs."""
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().float().numpy()
    values = np.asarray(audio, dtype=np.float32)
    if values.ndim > 1:
        values = values.mean(axis=0)
    return values.reshape(-1)


def segment_vocal_activity(
    audio,
    sample_rate: int = 16000,
    *,
    frame_ms: int = 10,
    threshold: float | None = None,
    min_activity_ms: int = 60,
    min_silence_ms: int = 120,
) -> list[dict]:
    """Segment audio into conservatively voiced regions.

    This is intentionally a deterministic VAD baseline rather than a claim of
    singing-specific model quality.  Energy is combined with hysteresis-like
    gap filling: short dips in a held note do not split a segment, while long
    quiet regions become safe boundaries for local forced alignment.  The
    returned records are suitable as soft constraints and carry extractor
    provenance for later calibration.
    """
    from . import onsets as onsets_mod

    values = _audio_array(audio)
    if values.size == 0:
        return []
    old_frame_ms = onsets_mod.FRAME_MS
    # energy_envelope has a module-level frame size for the onset code.  Its
    # default is the public 10 ms contract, so avoid mutating it for callers.
    if frame_ms != old_frame_ms:
        hop = max(1, int(sample_rate * frame_ms / 1000))
        usable = values.size // hop * hop
        if usable == 0:
            return []
        frames = values[:usable].reshape(-1, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        peak = float(rms.max())
        envelope = rms / peak if peak > 0 else rms
    else:
        envelope = onsets_mod.energy_envelope(values, sample_rate)
    if envelope.size == 0:
        return []

    floor = float(threshold if threshold is not None else onsets_mod.VOICED_FLOOR)
    active = envelope >= max(0.001, floor)
    silence_frames = max(1, int(round(min_silence_ms / frame_ms)))
    activity_frames = max(1, int(round(min_activity_ms / frame_ms)))

    # Fill only short inactive runs.  This preserves instrumental gaps while
    # preventing vibrato or consonant dips from fragmenting a phrase.
    inactive = ~active
    i = 0
    while i < inactive.size:
        if not inactive[i]:
            i += 1
            continue
        j = i
        while j < inactive.size and inactive[j]:
            j += 1
        if i > 0 and j < inactive.size and j - i < silence_frames:
            active[i:j] = True
        i = j

    regions: list[dict] = []
    i = 0
    while i < active.size:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < active.size and active[j]:
            j += 1
        if j - i >= activity_frames:
            values_in_region = envelope[i:j]
            regions.append(
                {
                    "start_ms": int(i * frame_ms),
                    "end_ms": int(j * frame_ms),
                    "activity": float(np.mean(values_in_region)),
                    "peak_activity": float(np.max(values_in_region)),
                    "confidence": float(
                        np.clip(np.mean(values_in_region) / max(floor, 1e-6), 0.0, 1.0)
                    ),
                    "source_experts": ["vocal_energy_vad"],
                    "provenance": {
                        "extractor": "energy_hysteresis_v1",
                        "frame_ms": frame_ms,
                        "threshold": floor,
                    },
                }
            )
        i = j
    return regions


def _normalise_anchor_word(word: str) -> str:
    return re.sub(r"[^\w]+", "", str(word).casefold(), flags=re.UNICODE)


def extract_alignment_anchors(
    words: Sequence[str],
    timings: list[dict] | None = None,
    *,
    audio=None,
    sample_rate: int = 16000,
    vocal_segments: list[dict] | None = None,
    min_confidence: float = 0.35,
) -> list[dict]:
    """Extract distinctive, auditable word anchors for hierarchical alignment.

    Rare and longer tokens are preferred, as are words immediately after a
    vocal re-entry.  Repeated short words are deliberately rejected because
    they are the most common source of wrong-chorus assignments.  Timestamps
    remain soft evidence unless a caller explicitly marks an anchor hard.
    """
    if not words:
        return []
    rows = timings or []
    normalised = [_normalise_anchor_word(word) for word in words]
    counts: dict[str, int] = {}
    for token in normalised:
        if token:
            counts[token] = counts.get(token, 0) + 1

    if vocal_segments is None and audio is not None:
        vocal_segments = segment_vocal_activity(audio, sample_rate)
    vocal_segments = vocal_segments or []
    anchors: list[dict] = []
    for index, word in enumerate(words):
        token = normalised[index]
        row = rows[index] if index < len(rows) else {}
        repeated_count = counts.get(token, 0)
        word_length = len(token)
        acoustic_conf = row.get("confidence", row.get("score", 0.5))
        try:
            acoustic_conf = float(acoustic_conf)
        except (TypeError, ValueError):
            acoustic_conf = 0.5
        acoustic_conf = float(np.clip(acoustic_conf, 0.0, 1.0))
        start_ms = row.get("start_ms")
        end_ms = row.get("end_ms")
        reentry = False
        if start_ms is not None:
            reentry = any(
                abs(float(start_ms) - float(region["start_ms"])) <= 100 for region in vocal_segments
            )
        rarity = 1.0 / max(1, repeated_count)
        length_score = float(np.clip((word_length - 2) / 8, 0.0, 1.0))
        reentry_score = 1.0 if reentry else 0.0
        confidence = float(
            np.clip(
                0.35 * rarity + 0.25 * length_score + 0.25 * acoustic_conf + 0.15 * reentry_score,
                0.0,
                1.0,
            )
        )
        # A unique token of at least five characters is a useful anchor even
        # when an aligner did not expose confidence.  Short/repeated tokens
        # must earn their way in through strong acoustic evidence.
        eligible = bool(
            token
            and ((repeated_count == 1 and word_length >= 5) or confidence >= min_confidence)
            and (repeated_count == 1 or word_length >= 7 or acoustic_conf >= 0.8)
        )
        if not eligible:
            continue
        anchors.append(
            {
                "index": index,
                "word": word,
                "start_ms": None if start_ms is None else int(start_ms),
                "end_ms": None if end_ms is None else int(end_ms),
                "confidence": confidence,
                "rarity": rarity,
                "repeated_count": repeated_count,
                "is_reentry": reentry,
                "hard": False,
                "reasons": [
                    reason
                    for reason, enabled in (
                        ("rare_token", repeated_count == 1),
                        ("long_token", word_length >= 7),
                        ("strong_acoustic_evidence", acoustic_conf >= 0.75),
                        ("vocal_reentry", reentry),
                    )
                    if enabled
                ],
                "source_experts": ["anchor_extractor", "forced_aligner"],
                "provenance": {"extractor": "anchor_first_v1"},
            }
        )
    return sorted(anchors, key=lambda anchor: anchor["index"])


def select_anchor_chain(
    anchors: list[dict],
    lyric_count: int,
    total_ms: int | None = None,
    *,
    max_anchors: int = 32,
) -> list[dict]:
    """Select the highest-scoring monotonic anchor chain by dynamic programming."""
    candidates = [
        anchor
        for anchor in anchors
        if 0 <= int(anchor.get("index", -1)) < lyric_count and anchor.get("start_ms") is not None
    ]
    candidates.sort(key=lambda anchor: (int(anchor["index"]), int(anchor["start_ms"])))
    if not candidates:
        return []
    scores = [float(anchor.get("confidence", 0.0)) for anchor in candidates]
    previous = [-1] * len(candidates)
    for i, current in enumerate(candidates):
        for j in range(i):
            prior = candidates[j]
            if int(prior["index"]) >= int(current["index"]):
                continue
            if int(prior["start_ms"]) > int(current["start_ms"]):
                continue
            gap_bonus = 0.05 if int(current["index"]) - int(prior["index"]) <= 8 else 0.0
            proposal = scores[j] + float(current.get("confidence", 0.0)) + gap_bonus
            if proposal > scores[i]:
                scores[i] = proposal
                previous[i] = j
    end = max(range(len(candidates)), key=lambda i: scores[i])
    chain: list[dict] = []
    while end >= 0:
        chain.append(candidates[end])
        end = previous[end]
    chain.reverse()
    if len(chain) > max_anchors:
        # Retain endpoints and the strongest interior anchors while preserving
        # order.  This bounds solver work on very long transcripts.
        interior = sorted(chain[1:-1], key=lambda a: a.get("confidence", 0), reverse=True)
        keep = [chain[0], *interior[: max(0, max_anchors - 2)], chain[-1]]
        chain = sorted({int(a["index"]): a for a in keep}.values(), key=lambda a: a["index"])
    for anchor in chain:
        anchor["chain_selected"] = True
        anchor.setdefault("provenance", {})["chain"] = "monotonic_dynamic_programming_v1"
    return chain


def _timing_bounds(timings: list[dict] | None, index: int) -> tuple[int | None, int | None]:
    if not timings or index >= len(timings):
        return None, None
    row = timings[index]
    return row.get("start_ms"), row.get("end_ms")


def detect_repeated_sections(
    words: Sequence[str],
    timings: list[dict] | None = None,
    *,
    min_words: int = 3,
    max_words: int = 24,
) -> dict:
    """Build a deterministic repeated-lyric section graph.

    This lyric-side structure is intentionally usable without a learned audio
    embedding.  It finds maximal repeated n-grams, emits occurrence windows,
    and labels the common repeated block as a chorus candidate.  Audio-based
    VAD boundaries can be supplied later as soft evidence by the optimizer.
    """
    tokens = [_normalise_anchor_word(word) for word in words]
    n = len(tokens)
    if n < min_words * 2:
        return {
            "sections": [],
            "repeated_groups": [],
            "graph": {"nodes": [], "edges": []},
            "provenance": {"detector": "lyric_ngram_v1"},
        }
    chosen: list[tuple[tuple[str, ...], list[int]]] = []
    covered: set[tuple[int, int]] = set()
    for size in range(min(max_words, n // 2), min_words - 1, -1):
        phrase_occurrences: dict[tuple[str, ...], list[int]] = {}
        for start in range(n - size + 1):
            phrase = tuple(tokens[start : start + size])
            if all(phrase) and phrase not in phrase_occurrences:
                phrase_occurrences[phrase] = []
            if all(phrase):
                phrase_occurrences[phrase].append(start)
        for phrase, occurrences in phrase_occurrences.items():
            if len(occurrences) < 2:
                continue
            spans = [(start, start + size) for start in occurrences]
            if any(span in covered for span in spans):
                continue
            chosen.append((phrase, occurrences))
            covered.update(spans)
    sections: list[dict] = []
    groups: list[dict] = []
    for group_id, (phrase, occurrences) in enumerate(chosen):
        occurrence_rows = []
        for occurrence_id, start in enumerate(occurrences):
            end = start + len(phrase)
            start_ms, _ = _timing_bounds(timings, start)
            _, end_ms = _timing_bounds(timings, end - 1)
            occurrence_rows.append(
                {
                    "occurrence": occurrence_id,
                    "start_index": start,
                    "end_index": end,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                }
            )
            sections.append(
                {
                    "section_id": f"repeat_{group_id}_{occurrence_id}",
                    "group_id": f"repeat_{group_id}",
                    "start_index": start,
                    "end_index": end,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "label": "chorus" if len(occurrences) >= 2 and len(phrase) >= 4 else "repeated",
                    "source_experts": ["lyric_structure"],
                    "provenance": {"detector": "maximal_repeated_ngram_v1"},
                }
            )
        groups.append(
            {
                "group_id": f"repeat_{group_id}",
                "phrase": " ".join(phrase),
                "occurrences": occurrence_rows,
                "confidence": min(1.0, 0.5 + 0.05 * len(phrase)),
            }
        )
    nodes = [section["section_id"] for section in sections]
    edges = [
        {
            "from": groups[i]["group_id"],
            "to": groups[i]["group_id"],
            "relation": "repeated_occurrence",
        }
        for i in range(len(groups))
    ]
    return {
        "sections": sections,
        "repeated_groups": groups,
        "graph": {"nodes": nodes, "edges": edges},
        "provenance": {
            "detector": "lyric_ngram_v1",
            "min_words": min_words,
            "max_words": max_words,
        },
    }


def build_soft_line_anchors(words: list[str], line_timings) -> list[dict]:
    """Map provider line timestamps to conservative word-level soft anchors.

    Provider timestamps are useful for locating choruses and long gaps, but are
    not trusted as word truth. Anchors are emitted only for contiguous matching
    lyric spans and are applied as a weak second optimizer pass.
    """
    if not words or not line_timings:
        return []

    def normalise(value: object) -> list[str]:
        return re.findall(r"[\w']+", str(value or "").casefold())

    flat_words = [tokens[0] if (tokens := normalise(word)) else "" for word in words]
    anchors: list[dict] = []
    cursor = 0
    for line_index, line in enumerate(line_timings):
        text = line.get("text", "") if isinstance(line, dict) else getattr(line, "text", "")
        line_words = normalise(text)
        if not line_words:
            continue
        found = None
        for start in range(cursor, max(cursor, len(flat_words) - len(line_words) + 1)):
            if flat_words[start : start + len(line_words)] == line_words:
                found = start
                break
        if found is None:
            # Matching later lines after a missed prefix is unsafe for repeated
            # choruses: the next occurrence can be mistaken for the first one.
            # It is better to discard the uncertain suffix than attach a
            # provider timestamp to the wrong lyric occurrence.
            break
        start_ms = (
            line.get("start_ms") if isinstance(line, dict) else getattr(line, "start_ms", None)
        )
        end_ms = line.get("end_ms") if isinstance(line, dict) else getattr(line, "end_ms", None)
        if start_ms is None or end_ms is None:
            continue
        end_index = found + len(line_words) - 1
        anchors.extend(
            (
                {
                    "index": found,
                    "start_ms": int(start_ms),
                    "confidence": 0.6,
                    "weight": PROVIDER_LINE_ANCHOR_WEIGHT,
                    "max_shift_ms": PROVIDER_LINE_ANCHOR_MAX_SHIFT_MS,
                    "hard": False,
                    "source": "provider_line_start",
                    "line_index": line_index,
                },
                {
                    "index": end_index,
                    "end_ms": int(end_ms),
                    "confidence": 0.6,
                    "weight": PROVIDER_LINE_ANCHOR_WEIGHT,
                    "max_shift_ms": PROVIDER_LINE_ANCHOR_MAX_SHIFT_MS,
                    "hard": False,
                    "source": "provider_line_end",
                    "line_index": line_index,
                },
            )
        )
        cursor = end_index + 1
    merged: dict[int, dict] = {}
    for anchor in anchors:
        current = merged.setdefault(anchor["index"], dict(anchor))
        for key in ("start_ms", "end_ms"):
            if anchor.get(key) is not None:
                current[key] = anchor[key]
        current["confidence"] = max(current.get("confidence", 0.0), anchor.get("confidence", 0.0))
        current.setdefault("line_indices", []).append(anchor["line_index"])
    return [merged[index] for index in sorted(merged)]


def build_audio_views(
    mix, vocals=None, sample_rate: int = 16000, *, include_enhanced: bool = True
) -> list[dict]:
    """Create instrumented mix, vocal, and lightly blended audio views."""
    mix_array = _audio_array(mix)
    vocal_array = _audio_array(vocals) if vocals is not None else None
    arrays: list[tuple[str, np.ndarray, list[str]]] = [
        ("original_mix", mix_array, ["original_mix"])
    ]
    if vocal_array is not None and vocal_array.size:
        arrays.append(("vocal_stem", vocal_array, ["separator", "vocal_stem"]))
        if include_enhanced:
            length = min(mix_array.size, vocal_array.size)
            arrays.append(
                (
                    "vocal_plus_mix",
                    0.8 * vocal_array[:length] + 0.2 * mix_array[:length],
                    ["separator", "original_mix", "vocal_mix"],
                )
            )
    views = []
    for name, array, experts in arrays:
        from . import onsets as onsets_mod

        envelope = onsets_mod.energy_envelope(array, sample_rate)
        rms = float(np.sqrt(np.mean(array * array))) if array.size else 0.0
        activity = float(np.mean(envelope >= onsets_mod.VOICED_FLOOR)) if envelope.size else 0.0
        views.append(
            {
                "name": name,
                "audio": array,
                "sample_rate": sample_rate,
                "diagnostics": {
                    "rms": rms,
                    "peak": float(np.max(np.abs(array))) if array.size else 0.0,
                    "vocal_occupancy": activity,
                    "artifact_score": float(np.clip(1.0 - activity, 0.0, 1.0)),
                },
                "source_experts": experts,
                "provenance": {"instrumentation": "multi_view_audio_v1"},
            }
        )
    return views


def instrument_audio_views(views: list[dict]) -> list[dict]:
    """Return compact diagnostics for views produced by :func:`build_audio_views`."""
    return [
        {
            "name": view.get("name", "unknown"),
            **dict(view.get("diagnostics", {})),
            "source_experts": list(view.get("source_experts", [])),
            "provenance": dict(view.get("provenance", {})),
        }
        for view in views
    ]


def global_constrained_optimize(
    expert_timings: list,
    total_ms: int,
    *,
    anchors: list[dict] | None = None,
    repetition: dict | None = None,
    view_diagnostics: list[dict] | None = None,
) -> list[dict]:
    """Fuse local expert predictions and solve monotonic boundaries globally.

    Expert rows are weighted by their exposed confidence/score, then projected
    jointly with recording bounds, minimum durations, and optional anchor
    constraints. Anchors may provide a bounded ``weight`` and ``max_shift_ms``
    when they are coarse evidence such as provider line timestamps. The solver
    is deliberately dependency-free and deterministic so its decisions can be
    reproduced from the returned provenance fields.
    """
    if not expert_timings:
        return []
    if isinstance(expert_timings[0], dict):
        expert_lists = [expert_timings]
    else:
        expert_lists = [rows for rows in expert_timings if rows]
    if not expert_lists:
        return []
    count = max(len(rows) for rows in expert_lists)
    anchor_by_index = {
        int(anchor["index"]): anchor for anchor in (anchors or []) if "index" in anchor
    }
    rows: list[dict] = []
    for index in range(count):
        candidates = [
            rows_for_expert[index]
            for rows_for_expert in expert_lists
            if index < len(rows_for_expert)
        ]
        if not candidates:
            continue
        weighted: list[tuple[dict, float, str]] = []
        for expert_id, candidate in enumerate(candidates):
            score = candidate.get("confidence", candidate.get("score", 0.65))
            try:
                weight = float(np.clip(float(score), 0.05, 1.0))
            except (TypeError, ValueError):
                weight = 0.65
            names = candidate.get("source_experts") or [f"expert_{expert_id}"]
            weighted.append((candidate, weight, ",".join(map(str, names))))
        denominator = sum(weight for _candidate, weight, _name in weighted)
        start = (
            sum(
                float(candidate.get("start_ms", 0)) * weight
                for candidate, weight, _name in weighted
            )
            / denominator
        )
        end = (
            sum(
                float(candidate.get("end_ms", candidate.get("start_ms", 0))) * weight
                for candidate, weight, _name in weighted
            )
            / denominator
        )
        uncertainty = float(
            np.sqrt(
                sum(
                    weight
                    * (
                        (float(candidate.get("start_ms", 0)) - start) ** 2
                        + (float(candidate.get("end_ms", start)) - end) ** 2
                    )
                    for candidate, weight, _name in weighted
                )
                / denominator
            )
            / 2.0
        )
        anchor = anchor_by_index.get(index)
        constraints = ["recording_bounds", "word_order", "minimum_word_duration"]
        anchor_id = None
        if anchor is not None and (
            anchor.get("start_ms") is not None or anchor.get("end_ms") is not None
        ):
            anchor_id = f"anchor_{index}"
            anchor_weight_raw = anchor.get("weight")
            if anchor.get("hard"):
                anchor_weight = 12.0
            elif anchor_weight_raw is not None:
                anchor_weight = float(np.clip(float(anchor_weight_raw), 0.05, 1.0))
            else:
                confidence_raw = anchor.get("confidence")
                confidence_value = 0.5 if confidence_raw is None else float(confidence_raw)
                anchor_weight = 4.0 * float(np.clip(confidence_value, 0.25, 1.0))

            max_shift_ms = anchor.get("max_shift_ms")
            if not anchor.get("hard") and max_shift_ms is not None:
                try:
                    max_shift = max(0.0, float(max_shift_ms))
                except (TypeError, ValueError):
                    max_shift = 0.0
            else:
                max_shift = None

            def bounded_target(current: float, requested: float, limit: float | None) -> float:
                target = float(requested)
                if limit is not None:
                    target = current + float(np.clip(target - current, -limit, limit))
                return target

            if anchor.get("start_ms") is not None:
                start = (
                    start * denominator
                    + bounded_target(start, anchor["start_ms"], max_shift) * anchor_weight
                ) / (denominator + anchor_weight)
            if anchor.get("end_ms") is not None:
                end = (
                    end * denominator
                    + bounded_target(end, anchor["end_ms"], max_shift) * anchor_weight
                ) / (denominator + anchor_weight)
            if anchor.get("hard"):
                constraints.append("hard_anchor")
            elif max_shift is not None:
                constraints.append("bounded_soft_anchor")
            else:
                constraints.append("soft_anchor")
        source_experts = sorted(
            {name for _candidate, _weight, name in weighted for name in name.split(",") if name}
        )
        base = dict(weighted[0][0])
        computed_uncertainty = max(
            10, int(round(uncertainty + (1.0 - max(weight for _c, weight, _n in weighted)) * 40))
        )
        existing_uncertainty = base.get("uncertainty_ms")
        if existing_uncertainty is not None:
            try:
                # Projection is not new evidence: never shrink an existing
                # uncertainty claim (R6.4/R6.6).
                prior_uncertainty = int(float(existing_uncertainty))
            except (TypeError, ValueError):
                prior_uncertainty = 0
            computed_uncertainty = max(computed_uncertainty, prior_uncertainty)
        base.update(
            {
                "start_ms": int(round(start)),
                "end_ms": int(round(end)),
                "uncertainty_ms": computed_uncertainty,
                "source_experts": source_experts,
                "provenance": merge_provenance(
                    base.get("provenance"),
                    {
                        "optimizer": "global_monotonic_projection_v1",
                        "constraints": constraints,
                        "anchor_id": anchor_id,
                        "repetition_graph": bool(repetition and repetition.get("repeated_groups")),
                        "audio_views": [
                            view.get("name")
                            for view in (view_diagnostics or [])
                            if view.get("name")
                        ],
                    },
                ),
            }
        )
        rows.append(base)
    projected = project_timings(rows, total_ms)
    for before, after in zip(rows, projected, strict=True):
        after["optimization_cost"] = int(
            abs(after["start_ms"] - before["start_ms"]) + abs(after["end_ms"] - before["end_ms"])
        )
        after.setdefault("provenance", {})["projected"] = bool(after.get("was_clamped"))
    return projected


# Public spelling used by callers that prefer the shorter name.
optimize_timings = global_constrained_optimize

# Keep the feature names discoverable for integrations that describe the
# hierarchy in domain terms.  These aliases do not change the existing Aligner
# class or timing-dict API.
find_vocal_segments = segment_vocal_activity
extract_anchors = extract_alignment_anchors
build_repetition_graph = detect_repeated_sections
build_multiview_audio = build_audio_views
constrained_optimize = global_constrained_optimize


class Aligner:
    """Word-level forced alignment using Qwen3-ForcedAligner-0.6B."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda"):
        self.model_id = model_id
        self.requested_device = device
        self.device = resolve_model_device(device)
        self.model: Qwen3ForcedAligner | None = None
        self._loaded = False

    def load(self):
        """Load the forced aligner."""
        if self._loaded:
            return
        if MOCK_MODE:
            logger.info("Mock mode: skipping aligner model load")
            self._loaded = True
            return

        self.device = resolve_model_device(self.requested_device)
        logger.info(f"Loading aligner model {self.model_id} on {self.device}...")
        try:
            from . import model_registry

            # Make sure the weights are on disk before allocating VRAM.
            model_registry.ensure_present("aligner")

            from qwen_asr import Qwen3ForcedAligner

            # Bound VRAM before allocating so the display server keeps its
            # reserve even if this model is larger than expected.
            gpu_guard.apply()

            try:
                self.model = Qwen3ForcedAligner.from_pretrained(
                    self.model_id,
                    dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                    device_map="cuda:0" if self.device == "cuda" else "cpu",
                )
            except Exception as exc:
                if self.device != "cuda" or not is_cuda_oom(exc):
                    raise
                logger.warning(
                    "Aligner CUDA allocation failed; retrying from system RAM: %s",
                    exc,
                )
                self.device = "cpu"
                self.model = None
                gpu_guard.release()
                self.model = Qwen3ForcedAligner.from_pretrained(
                    self.model_id,
                    dtype=torch.float32,
                    device_map="cpu",
                )
            self._loaded = True
            logger.info("Aligner model loaded.")
        except Exception as e:
            logger.error(f"Failed to load aligner model: {e}")
            self.unload()
            raise

    def unload(self):
        """Drop the model and return its VRAM to the driver."""
        self.model = None
        self._loaded = False
        gpu_guard.release()

    def _require_model(self) -> "Qwen3ForcedAligner":
        """Return the loaded model, or fail explicitly (R6.2)."""
        model = self.model
        if model is None:
            raise AlignmentError("aligner model is not loaded")
        return model

    def align(
        self,
        waveform: torch.Tensor,
        transcript: str,
        sample_rate: int = 16000,
        language: str | None = None,
        soft_line_timings=None,
        *,
        pre_separated: "PreSeparatedAudio | None" = None,
        job_artifacts: "AudioJobArtifacts | None" = None,
    ) -> list[dict]:
        """Align transcript words to audio timestamps.

        Args:
            waveform: 1-D tensor of audio samples.
            transcript: Text to align against the audio.
            sample_rate: Sample rate of ``waveform``.
            language: Qwen ASR's detected language. When omitted, the private
                English fallback is used for callers that already supply lyrics.
            pre_separated: Optional validated vocal stem matching ``waveform``;
                when provided, its waveform is used without another separation pass.
            job_artifacts: Optional owner used to reject a stem from a different job.

        Returns:
            List of dicts with 'word', 'start_ms', 'end_ms', one per whitespace
            token in ``transcript``, in transcript order.

        Raises:
            RuntimeError: If the aligner returns nothing usable, so the caller
                can fail explicitly rather than silently emitting fake timings.
            VocalSeparationError: If vocal separation is disabled, fails, or
                returns the original mix instead of an isolated stem.
        """
        validated_pre_separated = None
        if pre_separated is not None:
            validated_pre_separated = self._validate_pre_separated(
                pre_separated, sample_rate, job_artifacts
            )
            if validated_pre_separated.waveform.numel() != waveform.shape[-1]:
                raise VocalSeparationError(
                    "pre-separated audio length does not match the supplied waveform"
                )

        words = transcript.split()
        if not words:
            return []

        alignment_language = resolve_alignment_language(language)

        total_ms = int(waveform.shape[-1] / sample_rate * 1000)

        # Separate once and reuse: the vocal stem improves alignment, and its
        # energy envelope also drives onset snapping and silence detection.
        # An explicit wrapper has already crossed the separator's validation
        # boundary and must never send the raw mix through separation again.
        mix_audio = _audio_array(waveform)
        if validated_pre_separated is None:
            vocals = self._isolate_vocals(waveform, sample_rate)
        else:
            vocals = validated_pre_separated.waveform
        separated = validated_pre_separated is not None or vocals is not waveform
        waveform = vocals

        # Mock mode still exercises the same separation contract. It may use a
        # deterministic placeholder stem, but it must never turn the original
        # full mix into alignment input by skipping ``_isolate_vocals``.
        if MOCK_MODE:
            return evenly_distribute(words, total_ms)

        self.load()

        audio = waveform.detach().cpu().float().numpy()
        if audio.ndim > 1:
            audio = audio.mean(axis=0)

        duration_s = audio.shape[0] / sample_rate

        if duration_s > MAX_ALIGN_SECONDS:
            logger.info(
                "Audio is %.1fs, beyond the aligner's %.0fs limit; "
                "aligning in bounded timestamped lyric windows.",
                duration_s,
                MAX_ALIGN_SECONDS,
            )
            timings = self._align_in_chunks(
                audio,
                words,
                sample_rate,
                total_ms,
                alignment_language,
                soft_line_timings=soft_line_timings,
            )
        else:
            timings = self._align_once(audio, transcript, sample_rate, alignment_language)
            timings = self._reconcile(timings, words, total_ms)

        # Optional second pass: re-align small groups of words in narrow
        # windows around the first prediction, so the coarse buckets shrinks.
        if REFINE_WINDOWS and len(timings) > 1 and not MOCK_MODE:
            try:
                timings = self._refine_in_windows(
                    audio, words, timings, sample_rate, alignment_language
                )
            except Exception as e:
                logger.warning("Windowed refinement failed, keeping first pass: %s", e)
        timings = self._cross_check(timings, waveform, sample_rate)
        # Onsets are only legible in an isolated vocal; in a full mix every
        # drum hit looks like a word starting.
        if separated:
            timings = self._refine_with_onsets(timings, audio, sample_rate)
        if boundary_refinement_enabled():
            timings = self._refine_boundaries_10ms(timings, audio, sample_rate)
        if beat_refinement_enabled():
            timings = self._refine_with_beat_prior(timings, audio, sample_rate)
        from .calibration import annotate_timings

        timings = annotate_timings(timings)
        # Hierarchical evidence is attached after local expert passes so it can
        # never silently replace the established aligner API or model calls.
        vocal_segments = segment_vocal_activity(audio, sample_rate)
        anchors = extract_alignment_anchors(
            words,
            timings,
            sample_rate=sample_rate,
            vocal_segments=vocal_segments,
        )
        anchor_chain = select_anchor_chain(anchors, len(words), total_ms)
        provider_anchors = build_soft_line_anchors(words, soft_line_timings)
        acoustic_indices = {int(anchor["index"]) for anchor in anchor_chain if "index" in anchor}
        provider_anchors = [
            anchor for anchor in provider_anchors if int(anchor["index"]) not in acoustic_indices
        ]
        repetition = detect_repeated_sections(words, timings)
        view_diagnostics = instrument_audio_views(build_audio_views(mix_audio, audio, sample_rate))
        timings = global_constrained_optimize(
            [timings],
            total_ms,
            anchors=anchor_chain,
            repetition=repetition,
            view_diagnostics=view_diagnostics,
        )
        if provider_anchors:
            timings = global_constrained_optimize(
                [timings],
                total_ms,
                anchors=provider_anchors,
                repetition=repetition,
                view_diagnostics=view_diagnostics,
            )
            for timing in timings:
                timing.setdefault("provenance", {})["provider_soft_line_anchors"] = True
        return sanitize_timings(timings, total_ms)

    def align_batch(
        self,
        segments: list[tuple[torch.Tensor, str]],
        sample_rate: int = 16000,
        language: str | None = None,
        *,
        pre_separated_segments: "list[PreSeparatedAudio | None] | None" = None,
        job_artifacts: "AudioJobArtifacts | None" = None,
    ) -> list[list[dict]]:
        """Align audio segments in deterministic, resource-bounded batches (T3.3).

        ``Qwen3ForcedAligner.align`` accepts batched audio (list of
        ``(array, sr)`` tuples), so adjacent segments are grouped into bounded
        padded batches rather than one model call per sentence. Each segment is still
        treated independently: supplied pre-separated stems are reused, raw mixes
        are isolated, and tokens are reconciled to that segment's own words.

        In mock mode this falls back to per-segment :meth:`align`, so tests see
        exactly the even-distribution output they did before batching.

        Returns:
            One timing list per input ``(segment, text)``, in input order.
        """
        if pre_separated_segments is not None and len(pre_separated_segments) != len(segments):
            raise ValueError("pre-separated segment count must match the audio segment count")
        if not segments:
            return []
        max_seconds = align_batch_max_seconds()
        items = [
            BatchItem(index, int(segment.shape[-1]), len(text.encode("utf-8")))
            for index, (segment, text) in enumerate(segments)
        ]
        plans = plan_batches(
            items,
            sample_rate=sample_rate,
            limits=BatchLimits(
                max_items=align_batch_max_segments(),
                max_item_seconds=MAX_ALIGN_SECONDS,
                max_total_seconds=max_seconds,
                max_padded_samples=max(1, int(max_seconds * sample_rate)),
                max_tokens=4096,
            ),
        )
        ordered: list[list[dict] | None] = [None] * len(segments)
        for plan in plans:
            batch = [segments[index] for index in plan.indices]
            chunk_pre_separated = (
                None
                if pre_separated_segments is None
                else [pre_separated_segments[index] for index in plan.indices]
            )
            chunk_kwargs = {}
            if chunk_pre_separated is not None:
                chunk_kwargs["pre_separated_segments"] = chunk_pre_separated
            if job_artifacts is not None:
                chunk_kwargs["job_artifacts"] = job_artifacts
            results = self._align_batch_chunk(batch, sample_rate, language, **chunk_kwargs)
            if len(results) != len(plan.items):
                raise AlignmentError(
                    "batched aligner returned a result count different from its input"
                )
            for index, result in zip(plan.indices, results, strict=True):
                ordered[index] = result
        if any(result is None for result in ordered):  # pragma: no cover - planner invariant
            raise AlignmentError("batch planner left an alignment segment unprocessed")
        return [result for result in ordered if result is not None]

    def _align_batch_chunk(
        self,
        segments: list[tuple[torch.Tensor, str]],
        sample_rate: int = 16000,
        language: str | None = None,
        *,
        pre_separated_segments: "list[PreSeparatedAudio | None] | None" = None,
        job_artifacts: "AudioJobArtifacts | None" = None,
    ) -> list[list[dict]]:
        """Run one bounded batch after :meth:`align_batch` partitions input."""
        alignment_language = resolve_alignment_language(language)
        if pre_separated_segments is not None and len(pre_separated_segments) != len(segments):
            raise ValueError("pre-separated segment count must match the audio segment count")
        if MOCK_MODE:
            mocked: list[list[dict]] = []
            for index, (seg, text) in enumerate(segments):
                kwargs = {}
                if pre_separated_segments is not None and pre_separated_segments[index] is not None:
                    kwargs["pre_separated"] = pre_separated_segments[index]
                if job_artifacts is not None:
                    kwargs["job_artifacts"] = job_artifacts
                mocked.append(self.align(seg, text, sample_rate, alignment_language, **kwargs))
            return mocked

        # Reuse supplied vocal stems and isolate only raw-mix segments, then
        # hold the numpy arrays for the single batched forward pass below.
        audios: list[AudioLike] = []
        vocal_arrays: list[np.ndarray] = []
        texts: list[str] = []
        for index, (seg, text) in enumerate(segments):
            pre_separated = (
                None if pre_separated_segments is None else pre_separated_segments[index]
            )
            if pre_separated is None:
                vocals = self._isolate_vocals(seg, sample_rate)
            else:
                separated_audio = self._validate_pre_separated(
                    pre_separated, sample_rate, job_artifacts
                )
                vocals = separated_audio.waveform
                if vocals.numel() != seg.shape[-1]:
                    raise VocalSeparationError(
                        "pre-separated audio length does not match the supplied segment"
                    )
            audio = vocals.detach().cpu().float().numpy()
            if audio.ndim > 1:
                audio = audio.mean(axis=0)
            vocal_audio = audio.astype(np.float32)
            audios.append((vocal_audio, sample_rate))
            vocal_arrays.append(vocal_audio)
            texts.append(text)

        self.load()
        results = self._align_model_batch(audios, texts, alignment_language)

        out: list[list[dict]] = []
        for (seg, text), res, vocal_audio in zip(segments, results, vocal_arrays, strict=False):
            total_ms = int(seg.shape[-1] / sample_rate * 1000)
            words = text.split()
            items = self._result_to_items(res)
            timings = self._reconcile(items, words, total_ms)
            if boundary_refinement_enabled():
                timings = self._refine_boundaries_10ms(timings, vocal_audio, sample_rate)
            if beat_refinement_enabled():
                timings = self._refine_with_beat_prior(timings, vocal_audio, sample_rate)
            from .calibration import annotate_timings

            timings = annotate_timings(timings)
            out.append(sanitize_timings(timings, total_ms))
        return out

    def _align_model_batch(
        self,
        audios: list["AudioLike"],
        texts: list[str],
        language: str,
    ) -> list[object]:
        """Call Qwen within the planner ceiling; halve only on resource errors.

        The pinned ``qwen-asr==0.0.6`` forced-aligner wrapper processes the
        complete supplied batch in one processor/model call and has no
        internal batch-size guard. This adapter therefore owns that ceiling.
        """
        if len(audios) != len(texts):
            raise AlignmentError("audio/text batch lengths differ")
        model = self._require_model()
        output: list[object | None] = [None] * len(audios)

        def invoke(indices: tuple[int, ...]) -> None:
            audio_batch = [audios[index] for index in indices]
            text_batch = [texts[index] for index in indices]
            try:
                results = model.align(
                    audio=audio_batch,
                    text=text_batch,
                    language=language,
                )
            except Exception as exc:
                if not is_resource_failure(exc) or len(indices) <= 1:
                    raise
                middle = len(indices) // 2
                invoke(indices[:middle])
                invoke(indices[middle:])
                return
            if results is None or len(results) != len(indices):
                raise AlignmentError(
                    f"forced aligner returned {0 if results is None else len(results)} "
                    f"results for {len(indices)} inputs"
                )
            for index, result in zip(indices, results, strict=True):
                output[index] = result

        invoke(tuple(range(len(audios))))
        if any(result is None for result in output):
            raise AlignmentError("forced aligner left a batch result unmapped")
        return [result for result in output if result is not None]

    @staticmethod
    def _refine_with_onsets(timings: list[dict], vocals, sample_rate: int) -> list[dict]:
        """Nudge word starts onto vocal onsets and report unsingable words."""
        from . import onsets as onsets_mod

        if not onsets_mod.enabled() or not timings:
            return timings
        try:
            silent = onsets_mod.silent_words(timings, vocals, sample_rate)
            if silent:
                logger.warning(
                    "%d/%d words land where the vocal stem is silent "
                    "(first: %s). The lyrics likely contain lines the audio "
                    "does not sing; their timings are guesses.",
                    len(silent),
                    len(timings),
                    ", ".join(timings[i]["word"] for i in silent[:8]),
                )
            return onsets_mod.snap(timings, vocals, sample_rate)
        except Exception as e:
            logger.warning("Onset refinement failed, keeping timings: %s", e)
            return timings

    @staticmethod
    def _refine_boundaries_10ms(
        timings: list[dict], audio: np.ndarray, sample_rate: int
    ) -> list[dict]:
        """Run the trainable refiner interface with its deterministic fallback."""
        try:
            from .boundary_refiner import get_boundary_refiner

            return get_boundary_refiner().refine(timings, audio, sample_rate)
        except Exception as e:
            logger.warning("10 ms boundary refinement failed, keeping timings: %s", e)
            return timings

    @staticmethod
    def _refine_with_beat_prior(
        timings: list[dict], audio: np.ndarray, sample_rate: int
    ) -> list[dict]:
        """Apply a weak local beat prior, never a global beat snap."""
        try:
            from .beat_refiner import apply_beat_prior, estimate_beat_context

            context = estimate_beat_context(audio, sample_rate)
            return apply_beat_prior(
                timings,
                context,
                strength=beat_prior_strength(),
                max_shift_ms=beat_max_shift_ms(),
            )
        except Exception as e:
            logger.warning("Beat-aware refinement failed, keeping timings: %s", e)
            return timings

    # -- first pass helpers --------------------------------------------------

    def _align_once(
        self,
        audio: np.ndarray,
        transcript: str,
        sample_rate: int,
        language: str,
    ) -> list[dict]:
        """Run the aligner once over the whole clip and return raw timings."""
        results = self._require_model().align(
            audio=(audio.astype(np.float32), sample_rate),
            text=transcript,
            language=language,
        )
        if not results:
            raise RuntimeError("Aligner returned no results")

        items = getattr(results[0], "items", None)
        if not items:
            raise RuntimeError("Aligner returned no aligned items")

        return [
            {
                "word": item.text,
                "start_ms": int(round(item.start_time * 1000)),
                "end_ms": int(round(item.end_time * 1000)),
            }
            for item in items
        ]

    def _align_in_chunks(
        self,
        audio: np.ndarray,
        words: list[str],
        sample_rate: int,
        total_ms: int,
        language: str,
        *,
        soft_line_timings=None,
    ) -> list[dict]:
        """Align long audio only through bounded, explicitly indexed lyric lines.

        A whole over-limit clip is never used as a preliminary mapping pass.
        Provider line text must match the lyric tokens contiguously and each
        line's timestamps must anchor its audio window. Windows may overlap in
        audio because of edge padding, but their original lyric-index ranges
        are disjoint and are merged by those indices. If complete unambiguous
        coverage is unavailable, fail explicitly rather than proportionally
        distributing words over the recording.
        """
        if not soft_line_timings:
            raise LongAudioMappingError(
                "long audio requires contiguous timestamped lyric-line anchors; "
                "refusing an unbounded preliminary alignment or proportional mapping"
            )

        def field(value, name):
            return value.get(name) if isinstance(value, dict) else getattr(value, name, None)

        def lexical_tokens(value: str) -> list[str]:
            return re.findall(r"[\w']+", str(value or "").casefold())

        lyric_keys = [(lexical_tokens(word) or [""])[0] for word in words]
        windows: list[dict] = []
        cursor = 0
        for line_number, line in enumerate(soft_line_timings):
            line_text = field(line, "text")
            line_keys = lexical_tokens(line_text or "")
            if not line_keys:
                continue
            end_index = cursor + len(line_keys)
            if end_index > len(words) or lyric_keys[cursor:end_index] != line_keys:
                raise LongAudioMappingError(
                    f"provider line {line_number} does not map contiguously at lyric "
                    f"index {cursor}; long-audio chunk mapping is ambiguous"
                )
            raw_start_ms = field(line, "start_ms")
            raw_end_ms = field(line, "end_ms")
            try:
                if raw_start_ms is None or raw_end_ms is None:
                    raise TypeError("timestamp is missing")
                start_ms = float(raw_start_ms)
                end_ms = float(raw_end_ms)
            except (TypeError, ValueError):
                raise LongAudioMappingError(
                    f"provider line {line_number} has invalid timestamp anchors"
                ) from None
            if not (math.isfinite(start_ms) and math.isfinite(end_ms)):
                raise LongAudioMappingError(
                    f"provider line {line_number} has non-finite timestamp anchors"
                )
            if start_ms < 0 or end_ms <= start_ms or end_ms > total_ms + 1:
                raise LongAudioMappingError(
                    f"provider line {line_number} has out-of-range timestamp anchors"
                )
            pad = max(0, int(REFINE_WINDOW_PAD_MS))
            start_sample = max(0, int((start_ms - pad) * sample_rate / 1000))
            end_sample = min(
                int(audio.shape[0]),
                int(math.ceil((end_ms + pad) * sample_rate / 1000)),
            )
            if end_sample <= start_sample:
                raise LongAudioMappingError(
                    f"provider line {line_number} produces an empty audio window"
                )
            windows.append(
                {
                    "index": len(windows),
                    "line_number": line_number,
                    "word_start": cursor,
                    "word_end": end_index,
                    "start_sample": start_sample,
                    "end_sample": end_sample,
                    "offset_ms": int(start_sample * 1000 / sample_rate),
                }
            )
            cursor = end_index

        if cursor != len(words) or not windows:
            raise LongAudioMappingError(
                f"timestamped lyric lines cover {cursor} of {len(words)} words; "
                "long-audio alignment requires complete index coverage"
            )

        limits = BatchLimits(
            max_items=align_batch_max_segments(),
            max_item_seconds=MAX_ALIGN_SECONDS,
            max_total_seconds=MAX_ALIGN_SECONDS,
            max_padded_samples=int(MAX_ALIGN_SECONDS * sample_rate),
            max_tokens=4096,
        )
        plans = plan_batches(
            (
                BatchItem(
                    window["index"],
                    window["end_sample"] - window["start_sample"],
                    sum(
                        len(word.encode("utf-8"))
                        for word in words[window["word_start"] : window["word_end"]]
                    ),
                )
                for window in windows
            ),
            sample_rate=sample_rate,
            limits=limits,
        )
        aligned: list[dict | None] = [None] * len(words)
        for plan in plans:
            batch_windows = [windows[index] for index in plan.indices]
            audios: list[AudioLike] = []
            texts: list[str] = []
            for window in batch_windows:
                segment = audio[window["start_sample"] : window["end_sample"]]
                audios.append((segment.astype(np.float32), sample_rate))
                texts.append(" ".join(words[window["word_start"] : window["word_end"]]))
            results = self._align_model_batch(audios, texts, language)
            for window, result in zip(batch_windows, results, strict=True):
                first = window["word_start"]
                last = window["word_end"]
                line_words = words[first:last]
                span_ms = int((window["end_sample"] - window["start_sample"]) * 1000 / sample_rate)
                try:
                    segment_rows = self._reconcile(
                        self._result_to_items(result), line_words, span_ms
                    )
                except EmptyAlignmentError as exc:
                    raise LongAudioMappingError(
                        f"anchored line at lyric index {first} had no usable acoustic alignment",
                        partial_timings=[row for row in aligned if row is not None],
                    ) from exc
                except Exception as exc:
                    raise LongAudioChunkError(
                        f"bounded alignment failed at lyric index {first}: {exc}",
                        partial_timings=[row for row in aligned if row is not None],
                    ) from exc
                offset_ms = window["offset_ms"]
                for word_index, row in zip(range(first, last), segment_rows, strict=True):
                    if aligned[word_index] is not None:
                        raise LongAudioMappingError(
                            f"lyric index {word_index} was mapped more than once",
                            partial_timings=[r for r in aligned if r is not None],
                        )
                    aligned[word_index] = {
                        **row,
                        "word": words[word_index],
                        "start_ms": int(row["start_ms"] + offset_ms),
                        "end_ms": int(row["end_ms"] + offset_ms),
                    }
        if any(row is None for row in aligned):
            raise LongAudioMappingError(
                "bounded aligner calls did not map every lyric token",
                partial_timings=[row for row in aligned if row is not None],
            )
        return [row for row in aligned if row is not None]

    @staticmethod
    def _result_to_items(result) -> list[dict]:
        """Convert one ``ForcedAlignResult`` to the ``_align_once`` dict form.

        Returns an empty list when the result carries no items, matching the
        failure signalling the per-window path used before batching.
        """
        items = getattr(result, "items", None)
        if not items:
            return []
        return [
            {
                "word": item.text,
                "start_ms": int(round(item.start_time * 1000)),
                "end_ms": int(round(item.end_time * 1000)),
            }
            for item in items
        ]

    def _refine_in_windows(
        self,
        audio: np.ndarray,
        words: list[str],
        timings: list[dict],
        sample_rate: int,
        language: str,
    ) -> list[dict]:
        """Refine indexed lyric windows in batches bounded by every resource cap.

        Only lightweight index/sample metadata is retained for all windows;
        audio slices are materialized for the current batch alone. If a
        predicted window is too large, it is recursively split at original
        lyric-token boundaries. A single overlarge word window is rejected
        from refinement and retains its first-pass evidence.
        """
        if len(timings) != len(words):
            return timings
        max_seconds = align_batch_max_seconds()
        limits = BatchLimits(
            max_items=align_batch_max_segments(),
            max_item_seconds=MAX_ALIGN_SECONDS,
            max_total_seconds=max_seconds,
            max_padded_samples=max(1, int(max_seconds * sample_rate)),
            max_tokens=4096,
        )
        windows: list[dict] = []

        def add_window(start_index: int, end_index: int) -> None:
            first = timings[start_index]
            last = timings[end_index - 1]
            centre_start = int(first["start_ms"] - REFINE_WINDOW_PAD_MS)
            centre_end = int(last["end_ms"] + REFINE_WINDOW_PAD_MS)
            start_sample = max(0, int(centre_start * sample_rate / 1000))
            end_sample = min(audio.shape[0], int(centre_end * sample_rate / 1000))
            sample_count = max(0, end_sample - start_sample)
            token_count = sum(len(word.encode("utf-8")) for word in words[start_index:end_index])
            oversize = (
                sample_count > limits.max_padded_samples
                or sample_count > limits.max_item_seconds * sample_rate
                or token_count > limits.max_tokens
            )
            if oversize and end_index - start_index > 1:
                middle = start_index + (end_index - start_index) // 2
                add_window(start_index, middle)
                add_window(middle, end_index)
                return
            if sample_count <= 0 or sample_count * 1000 / sample_rate < 200 or oversize:
                windows.append(
                    {
                        "index": len(windows),
                        "word_start": start_index,
                        "word_end": end_index,
                        "skip": True,
                    }
                )
                return
            windows.append(
                {
                    "index": len(windows),
                    "word_start": start_index,
                    "word_end": end_index,
                    "start_sample": start_sample,
                    "end_sample": end_sample,
                    "offset_ms": int(start_sample * 1000 / sample_rate),
                    "skip": False,
                }
            )

        start_index = 0
        while start_index < len(words):
            end_index = min(len(words), start_index + max(1, REFINE_WINDOW_WORDS))
            add_window(start_index, end_index)
            start_index = end_index

        valid = [window for window in windows if not window["skip"]]
        if not valid:
            return timings
        items = [
            BatchItem(
                window["index"],
                window["end_sample"] - window["start_sample"],
                sum(
                    len(word.encode("utf-8"))
                    for word in words[window["word_start"] : window["word_end"]]
                ),
            )
            for window in valid
        ]
        plans = plan_batches(items, sample_rate=sample_rate, limits=limits)
        refined = list(timings)
        for plan in plans:
            batch_windows = [windows[index] for index in plan.indices]
            audios: list[AudioLike] = []
            texts: list[str] = []
            for window in batch_windows:
                segment = audio[window["start_sample"] : window["end_sample"]]
                audios.append((segment.astype(np.float32), sample_rate))
                texts.append(" ".join(words[window["word_start"] : window["word_end"]]))
            results = self._align_model_batch(audios, texts, language)
            for window, result in zip(batch_windows, results, strict=True):
                first = window["word_start"]
                end = window["word_end"]
                segment_words = words[first:end]
                segment_items = self._result_to_items(result)
                span_ms = int((window["end_sample"] - window["start_sample"]) * 1000 / sample_rate)
                try:
                    segment_rows = self._reconcile(segment_items, segment_words, span_ms)
                except EmptyAlignmentError:
                    # No usable acoustic result: retain the first-pass rows.
                    continue
                if len(segment_rows) != end - first:
                    continue
                offset_ms = window["offset_ms"]
                for index, row in zip(range(first, end), segment_rows, strict=True):
                    refined[index] = {
                        **row,
                        "word": words[index],
                        "start_ms": int(row["start_ms"] + offset_ms),
                        "end_ms": int(row["end_ms"] + offset_ms),
                    }
        return refined

    @staticmethod
    def _cross_check(timings: list[dict], waveform: torch.Tensor, sample_rate: int) -> list[dict]:
        """Refine timings by averaging in an independent aligner's opinion.

        Qwen quantises timestamps to 80 ms buckets and occasionally misplaces a
        word by a second or more; the CTC aligner works at 20 ms resolution and
        fails elsewhere. Averaging two independent error distributions beats
        either alone, which the benchmark in ``eval/`` measures directly.
        """
        from . import ctc_aligner as ctc_mod

        if not ctc_mod.enabled() or not timings:
            return timings
        try:
            words = [t["word"] for t in timings]
            secondary = ctc_mod.get_ctc_aligner().align(waveform, words, sample_rate)
            bad = ctc_mod.disagreements(timings, secondary)
            if bad:
                logger.info(
                    "Aligners disagree by >500ms on %d/%d words: %s",
                    len(bad),
                    len(timings),
                    ", ".join(w for _, w, _ in bad[:8]),
                )
            fused = ctc_mod.fuse(timings, secondary)
            from .calibration import annotate_timings

            return annotate_timings(fused, secondary=secondary)
        except Exception as e:
            logger.warning("Cross-check alignment failed, keeping primary: %s", e)
            return timings

    @staticmethod
    def _validate_pre_separated(
        pre_separated: "PreSeparatedAudio",
        sample_rate: int,
        job_artifacts: "AudioJobArtifacts | None",
    ) -> "PreSeparatedAudio":
        """Validate an explicit vocal stem and its optional owning job."""
        from . import separator as separator_mod

        if not isinstance(pre_separated, separator_mod.PreSeparatedAudio):
            raise TypeError("pre_separated must be a PreSeparatedAudio wrapper")
        return separator_mod.separate_for_job(
            pre_separated,
            sample_rate,
            job_cache=job_artifacts,
        )

    @staticmethod
    def _isolate_vocals(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Return an isolated vocal stem, never the original full mix."""
        from . import separator as separator_mod

        if not separator_mod.enabled():
            raise VocalSeparationError(
                "Vocal separation is required for alignment but is disabled; "
                "unset TTML_FIXER_SEPARATE_VOCALS=false and restart the backend"
            )
        try:
            vocals = separator_mod.get_separator().separate(waveform, sample_rate)
            same_mix = vocals is waveform
            if (
                not same_mix
                and isinstance(vocals, torch.Tensor)
                and isinstance(waveform, torch.Tensor)
                and tuple(vocals.shape) == tuple(waveform.shape)
            ):
                # A failed/mock separator can return a cloned tensor instead of
                # the exact input object. Treat an identical clone as the same
                # full mix and fail closed rather than trusting object identity.
                same_mix = torch.equal(vocals.detach().cpu(), waveform.detach().cpu())
            if same_mix:
                raise VocalSeparationError("Vocal separator returned the original full mix")
            if not isinstance(vocals, torch.Tensor) or vocals.numel() == 0:
                raise VocalSeparationError("Vocal separator returned an empty or invalid stem")
            logger.info("Aligning against the separated vocal stem.")
            return vocals
        except VocalSeparationError:
            raise
        except Exception as e:
            raise VocalSeparationError(
                "Vocal separation failed; refusing to align the full mix"
            ) from e
        finally:
            # On high-headroom deployments keep Demucs warm just like the
            # transcriber and aligner. The low-VRAM policy retains the old
            # eager release behavior.
            if not keep_models_loaded():
                # Best-effort cleanup: an unload failure must not mask the
                # alignment result.
                with contextlib.suppress(Exception):
                    separator_mod.get_separator().unload()

    @staticmethod
    def _reconcile(timings: list[dict], words: list[str], total_ms: int) -> list[dict]:
        """Make the aligner's tokens line up 1:1 with ``words``.

        Explicit token mapping (R6.1), never count-only reconciliation:

        * Equal counts still verify spelling lexically and retain every
          caller-provided evidence key. Same count does not mean the same
          words; lexical mismatches keep explicit uncertainty labels.
        * Unequal counts are mapped explicitly (merged/split/partial model
          tokens) with the model's evidence retained per display token.
          Tokens without acoustic support receive explicitly non-acoustic
          rows, never hidden even-spacing (R6.2/R6.4).
        * Empty acoustic output fails with a typed error (R6.2).
        """
        if not words:
            return []
        if not timings:
            raise EmptyAlignmentError(f"aligner returned no acoustic tokens for {len(words)} words")
        if len(timings) == len(words):
            # Positional mapping: keep the model's timings and all evidence,
            # but restore the caller's spelling (casing and punctuation) so
            # the TTML matches the input lyrics.
            rows: list[dict] = []
            for index, (word, timing) in enumerate(zip(words, timings, strict=True)):
                row = dict(timing)
                row["word"] = word
                status = _lexical_status(word, timing.get("word", ""))
                row["token_mapping"] = {
                    "display_index": index,
                    "model_token_indices": [index],
                    "model_tokens": [timing.get("word")],
                    "kind": "positional",
                    "lexical": status,
                }
                if status in ("mismatch", "unverifiable"):
                    row.setdefault("token_state", "uncertain")
                    row.setdefault("uncertainty_ms", _row_span_hint(timing))
                rows.append(row)
            return rows

        logger.warning(
            "Aligner returned %d tokens for %d words; mapping explicitly.",
            len(timings),
            len(words),
        )
        return _map_model_rows_to_words(timings, words, total_ms)


def project_timings(timings: list[dict], total_ms: int) -> list[dict]:
    """Globally project boundaries onto the legal monotonic timing set.

    The projected sequence minimises squared boundary movement subject to the
    invariants the formatter needs: recording bounds, ordered words, and a
    minimum duration for every word when the clip is long enough.  This replaces
    suffix-shifting sanitizers with an isotonic projection over all starts and
    ends, so one bad boundary is absorbed by its local neighbourhood rather than
    dragging the rest of the song late.
    """
    if not timings:
        return []
    total_ms = max(0, int(total_ms))
    n = len(timings)
    effective_min = MIN_WORD_MS if n * MIN_WORD_MS <= total_ms else 0
    required_before: list[int] = []
    required = 0
    observed: list[float] = []
    for raw in timings:
        start = float(raw.get("start_ms", 0))
        end = float(raw.get("end_ms", start))
        if end < start:
            start, end = end, start
        required_before.append(required)
        observed.append(start - required)
        required += effective_min
        required_before.append(required)
        observed.append(end - required)

    # Pool-adjacent-violators algorithm. Subtracting the cumulative required
    # word durations turns ``start <= end-MIN <= next_start-MIN`` into a plain
    # nondecreasing sequence projection.
    blocks: list[dict[str, float]] = []
    upper = total_ms - required_before[-1]
    for value in observed:
        blocks.append({"sum": value, "weight": 1.0, "count": 1})
        while len(blocks) >= 2:
            left = blocks[-2]["sum"] / blocks[-2]["weight"]
            right = blocks[-1]["sum"] / blocks[-1]["weight"]
            if left <= right:
                break
            merged = {
                "sum": blocks[-2]["sum"] + blocks[-1]["sum"],
                "weight": blocks[-2]["weight"] + blocks[-1]["weight"],
                "count": int(blocks[-2]["count"] + blocks[-1]["count"]),
            }
            blocks[-2:] = [merged]

    adjusted: list[float] = []
    for block in blocks:
        mean = block["sum"] / block["weight"]
        mean = min(max(mean, 0.0), float(upper))
        adjusted.extend([mean] * int(block["count"]))

    rows: list[dict] = []
    for i, raw in enumerate(timings):
        start = int(round(adjusted[2 * i] + required_before[2 * i]))
        end = int(round(adjusted[2 * i + 1] + required_before[2 * i + 1]))
        start = max(0, min(start, total_ms))
        end = max(start, min(end, total_ms))
        changed = start != int(raw.get("start_ms", 0)) or end != int(raw.get("end_ms", start))
        rows.append(
            {
                **raw,
                "word": raw.get("word", ""),
                "start_ms": start,
                "end_ms": end,
                "was_clamped": bool(raw.get("was_clamped", False) or changed),
            }
        )
    return rows


def sanitize_timings(timings: list[dict], total_ms: int) -> list[dict]:
    """Backward-compatible name for the global timing projection."""
    return project_timings(timings, total_ms)


_aligner: Aligner | None = None


def get_aligner(model_id: str | None = None) -> Aligner:
    """Get or create a singleton aligner instance."""
    global _aligner
    if _aligner is None:
        _aligner = Aligner(model_id=model_id or DEFAULT_MODEL_ID)
    return _aligner
