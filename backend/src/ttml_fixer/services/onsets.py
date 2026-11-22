"""Refine word boundaries against the vocal energy envelope.

A forced aligner works on learned acoustic features and predicts boundaries at
whatever resolution its architecture allows. Qwen3-ForcedAligner classifies
into 80 ms buckets, so even a perfect prediction can sit 40 ms from the truth,
and in practice the error is larger.

The vocal stem carries a much sharper signal. When a singer starts a word after
a pause, the energy envelope rises within a few milliseconds, and that rise is
observable without any model. This module snaps predicted boundaries onto those
rises, but only where the evidence is unambiguous:

* the correction must be small, so a word is nudged rather than relocated;
* a boundary is only moved to a *silence-to-voice transition*, so a boundary
  inside continuous singing, where no onset is visible, is left alone;
* ordering is preserved, so snapping can never make a word overlap its
  neighbour or run backwards.

The conservatism is the point. An aligner that is roughly right everywhere is
more useful than one that is exact in places and badly wrong elsewhere.
"""

from __future__ import annotations

import logging

import numpy as np

from ..constants import (
    MAX_SNAP_MS,
    VOICED_FLOOR,
    pitch_onsets_enabled,
    snap_onsets_enabled,
    spectral_flux_enabled,
)
from ..constants import SNAP_GAP_WIDEN_CEIL_MS as GAP_WIDEN_CEIL_MS
from ..constants import SNAP_GAP_WIDEN_MS_PER_S as GAP_WIDEN_MS_PER_S

logger = logging.getLogger(__name__)

#: Envelope resolution. 10 ms is finer than any aligner's output and coarse
#: enough that a single glottal pulse does not read as an onset.
FRAME_MS = 10

#: Silence required before a rise for it to count as a word onset.
MIN_SILENCE_MS = 40


def enabled() -> bool:
    """Whether onset snapping should run."""
    return snap_onsets_enabled()


def energy_envelope(vocals: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Per-frame RMS energy of the vocal stem, normalised to a 0..1 peak."""
    hop = max(1, int(sample_rate * FRAME_MS / 1000))
    usable = len(vocals) // hop * hop
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    frames = np.asarray(vocals[:usable], dtype=np.float32).reshape(-1, hop)
    rms = np.sqrt((frames**2).mean(axis=1))
    peak = float(rms.max())
    return (rms / peak) if peak > 0 else rms


def find_onsets(envelope: np.ndarray) -> np.ndarray:
    """Frame indices where voice begins after at least a short silence.

    Vectorized form of the historical frame loop. A rising edge is kept only
    when the ``quiet_frames`` frames strictly before it are all silent, so a
    single spurious voiced frame does not read as an onset. The ``quiet_run``
    test is a convolution of ``~voiced`` with an all-ones kernel: the windowed
    quiet count is ``== quiet_frames`` exactly when that window holds no voice.
    """
    if envelope.size == 0:
        return np.zeros(0, dtype=np.int64)
    voiced = envelope > VOICED_FLOOR
    quiet_frames = max(1, MIN_SILENCE_MS // FRAME_MS)

    # Pad the leading silence so onsets in the first few frames behave the same
    # as the loop did. Then, for every frame i, count quiet frames in the
    # window ``[i - quiet_frames, i)`` in one vectorized pass.
    padded = np.concatenate([np.zeros(quiet_frames, dtype=bool), voiced])
    cum_quiet = np.concatenate([[0], np.cumsum(~padded)])
    idx = np.arange(quiet_frames, len(padded))
    window_quiet = np.zeros(len(padded), dtype=bool)
    window_quiet[quiet_frames:] = (cum_quiet[idx] - cum_quiet[idx - quiet_frames]) == quiet_frames

    # Rising edge (voiced now, silent one frame ago) with a quiet run behind.
    rising = padded & ~np.concatenate([[False], padded[:-1]]) & window_quiet
    # The loop recorded ``i - quiet_frames``; flatnonzero of the padded array
    # yields i, so subtract the pad back off.
    return (np.flatnonzero(rising) - quiet_frames).astype(np.int64)


# -- spectral-flux onsets --------------------------------------------------


def _spectral_flux_onsets(
    vocals: np.ndarray, sample_rate: int, *, frame_ms: int = FRAME_MS
) -> np.ndarray:
    """Onset frame indices from positive spectral flux, at ``frame_ms`` cadence.

    Plosives (p/t/k) and fricatives (s/f) carry sharp spectral changes with low
    RMS energy, so an RMS-only envelope misses them. Spectral flux - the sum of
    positive magnitude changes across FFT bins between adjacent frames - rises
    sharply at a consonant release even when the RMS envelope is flat.

    The output is a set of frame indices at ``frame_ms`` resolution so that it
    can be merged with the energy-detected onsets cleanly.
    """
    hop = max(1, int(sample_rate * frame_ms / 1000))
    n_fft = max(512, 1 << int(np.ceil(np.log2(hop * 4))))
    usable = len(vocals) // hop * hop
    if usable < n_fft:
        return np.zeros(0, dtype=np.int64)

    # Frame the audio at hop intervals and take an STFT magnitude.  The sliding
    # window view is only used by the librosa-free fallback below, so it is
    # computed there instead of here.
    try:
        from librosa import stft

        spec = stft(
            np.asarray(vocals, dtype=np.float32),
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
        )
        mag = np.abs(spec).astype(np.float32).T
    except Exception:
        # Fallback when librosa is unavailable: a naive Hann-windowed DFT.
        window = np.hanning(n_fft).astype(np.float32)
        framed = (
            np.lib.stride_tricks.sliding_window_view(np.asarray(vocals, dtype=np.float32), n_fft)[
                ::hop
            ]
            * window
        )
        mag = np.abs(np.fft.rfft(framed, axis=-1)).astype(np.float32)

    if mag.shape[0] < 2:
        return np.zeros(0, dtype=np.int64)
    # Positive half-wave rectified flux.
    flux = np.maximum(0.0, np.diff(mag, axis=0)).sum(axis=1)
    if float(flux.max()) <= 0:
        return np.zeros(0, dtype=np.int64)
    flux = flux / float(flux.max())
    # A peak-pick: a local maximum above a threshold, separated by the same
    # MIN_SILENCE_MS spacing used for energy onsets so the two lists merge.
    threshold = 0.15
    prom = np.r_[0, flux, 0]
    is_peak = (prom[1:-1] > prom[:-2]) & (prom[1:-1] >= prom[2:])
    indices = np.where(is_peak & (flux > threshold))[0]
    if indices.size == 0:
        return np.zeros(0, dtype=np.int64)
    # Suppress picks that are too close together so noise does not dominate.
    min_gap = max(1, MIN_SILENCE_MS // frame_ms)
    keep_idx = [int(indices[0])]
    for j in indices[1:]:
        if int(j) - keep_idx[-1] >= min_gap:
            keep_idx.append(int(j))
    return np.asarray(keep_idx, dtype=np.int64) + 1  # +1: diff shifted one frame


# -- pitch-based onsets ----------------------------------------------------


def _pitch_onsets(vocals: np.ndarray, sample_rate: int, *, frame_ms: int = FRAME_MS) -> np.ndarray:
    """Onset frame indices from pitch resets (new syllable / new note).

    Sustained vowels have low spectral flux after the attack, but a new
    syllable usually begins with a fresh glottal pulse train that pyin can
    detect as a pitch segment start. This returns the first frame of each
    contiguous voiced pitch region.
    """
    try:
        import librosa
    except Exception:
        return np.zeros(0, dtype=np.int64)

    try:
        f0, voiced, _ = librosa.pyin(
            np.asarray(vocals, dtype=np.float32),
            fmin=60,
            fmax=500,
            sr=sample_rate,
            frame_length=2048,
            hop_length=max(1, int(sample_rate * frame_ms / 1000)),
            fill_na=np.nan,
        )
    except Exception:
        return np.zeros(0, dtype=np.int64)

    # Edge: rising from unvoiced (or nan) to voiced. The first frame is
    # treated as preceded by silence, matching the loop's ``prev_voiced=False``
    # seed. Vectorized as a single boolean mask.
    rising = voiced & np.concatenate([[True], ~voiced[:-1]])
    return np.flatnonzero(rising).astype(np.int64)


def _gather_onsets(vocals: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Union of energy, spectral-flux and pitch onsets, as frames and ms.

    Returns (frames, ms) so the caller can avoid recomputing.
    """
    envelope = energy_envelope(vocals, sample_rate)
    energy_on = find_onsets(envelope)
    frames = energy_on
    if spectral_flux_enabled():
        flux = _spectral_flux_onsets(vocals, sample_rate)
        if flux.size:
            frames = np.union1d(frames, flux).astype(np.int64)
    if pitch_onsets_enabled():
        pitch = _pitch_onsets(vocals, sample_rate)
        if pitch.size:
            frames = np.union1d(frames, pitch).astype(np.int64)
    frames = np.unique(frames)
    onset_ms = frames * FRAME_MS
    return frames, onset_ms


def _nearest_indices(sorted_values: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Indices into sorted ``sorted_values`` nearest to each ``query`` value.

    Equivalent to ``argmin(|sorted_values - q|)`` per query, including the
    tie-break: when a query sits exactly between two sorted values, the lower
    index wins, which is what ``argmin`` returns for the first minimum. Built
    on a single vectorized ``searchsorted`` pass instead of an O(n) scan per
    query.
    """
    n = sorted_values.size
    # First index whose value is >= query.
    pos = np.searchsorted(sorted_values, query, side="left")
    # Right candidate: the first occurrence of the smallest value >= query.
    right = np.minimum(n - 1, pos)
    # Left candidate value: the largest value < query. Resolve to the first
    # index of that value so duplicate runs resolve like argmin's first-min.
    left = np.maximum(0, pos - 1)
    left = np.searchsorted(sorted_values, sorted_values[left], side="left")
    has_left = pos > 0
    has_right = pos < n
    dist_left = np.where(has_left, query - sorted_values[left], np.inf)
    dist_right = np.where(has_right, sorted_values[right] - query, np.inf)
    # Ties favour the left (lower) index, matching argmin.
    pick_left = dist_left <= dist_right
    return np.where(pick_left, left, right)


def snap(
    timings: list[dict],
    vocals: np.ndarray,
    sample_rate: int = 16000,
) -> list[dict]:
    """Pull word starts onto nearby vocal onsets.

    Three onset signals may be merged before snapping:

    * RMS energy (always): catches silence-to-voice edges, the strongest cue.
    * Spectral flux (env ``TTML_FIXER_SPECTRAL_FLUX``): catches consonant
      releases that the RMS envelope misses, even mid-phrase.
    * Pitch resets (env ``TTML_FIXER_PITCH_ONSETS``): catches syllable starts
      when both of the above are flat, useful for sustained singing.

    The snap window widens after a long preceding silence, because the aligner
    can drift further off when a word begins after an instrumental gap.

    Args:
        timings: Word timings in chronological order.
        vocals: The separated vocal stem, same timeline as the timings.
        sample_rate: Sample rate of ``vocals``.

    Returns:
        Timings with starts adjusted where an onset clearly supports it. Word
        order, word count and text are always preserved.
    """
    if not timings or vocals is None or len(vocals) == 0:
        return timings

    _, onset_ms = _gather_onsets(vocals, sample_rate)
    if onset_ms.size == 0:
        return timings

    # Nearest vocal onset for every word in one vectorized searchsorted pass.
    starts = np.asarray([t["start_ms"] for t in timings], dtype=np.float64)
    candidates = onset_ms[_nearest_indices(onset_ms, starts)]

    adjusted = []
    moved = 0
    for i, t in enumerate(timings):
        start = t["start_ms"]
        # Adaptive snap window: widen with the preceding gap length, because a
        # word re-entering from a long silence can be displaced further than
        # the default MAX_SNAP_MS.
        prev_start = adjusted[-1]["end_ms"] if adjusted else 0
        gap_s = max(0.0, (start - prev_start) / 1000.0)
        snap_limit = int(
            min(
                GAP_WIDEN_CEIL_MS,
                MAX_SNAP_MS + gap_s * GAP_WIDEN_MS_PER_S,
            )
        )

        # Never move a start past the previous word's start or the next one's,
        # so snapping cannot reorder the lyrics.
        lower = adjusted[-1]["start_ms"] + 1 if adjusted else 0
        upper = timings[i + 1]["start_ms"] if i + 1 < len(timings) else start + snap_limit

        candidate = int(candidates[i])
        delta = candidate - start

        if abs(delta) <= snap_limit and lower <= candidate < max(lower + 1, upper):
            new_start = candidate
            moved += 1
        else:
            new_start = start

        end = max(t["end_ms"], new_start + 1)
        adjusted.append({**t, "start_ms": new_start, "end_ms": end})

    if moved:
        logger.info("Snapped %d/%d word starts onto vocal onsets.", moved, len(timings))
    return adjusted


def silent_words(timings: list[dict], vocals: np.ndarray, sample_rate: int = 16000) -> list[int]:
    """Indices of words placed where the vocal stem carries no energy.

    A word can only land in silence if the lyrics and the audio disagree: an
    extra chorus repeat in the lyrics sheet, a spoken intro that was never
    transcribed, or a verse the artist dropped. The aligner has to put those
    words *somewhere*, and where it puts them is meaningless. Surfacing them is
    more honest than letting them sit in the output looking like real timings.
    """
    if not timings or vocals is None or len(vocals) == 0:
        return []

    envelope = energy_envelope(vocals, sample_rate)
    voiced = envelope > VOICED_FLOOR

    # Same per-word frame windows the loop used, computed vectorized. Each
    # word spans ``[a, b)`` frames; a word is silent iff its span holds no
    # voiced frame, tested with a prefix sum of ``voiced``.
    sa = np.asarray([t["start_ms"] // FRAME_MS for t in timings], dtype=np.int64)
    ea = np.asarray([t["end_ms"] // FRAME_MS for t in timings], dtype=np.int64)
    a = np.minimum(len(voiced) - 1, np.maximum(0, sa))
    b = np.minimum(len(voiced), np.maximum(a + 1, ea))
    cum_voiced = np.concatenate([[0], np.cumsum(voiced)])
    has_voice = (cum_voiced[b] - cum_voiced[a]) > 0
    return np.flatnonzero(~has_voice).astype(int).tolist()
