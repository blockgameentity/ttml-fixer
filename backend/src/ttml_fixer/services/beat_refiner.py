"""Local tempo and beat-aware refinement hooks.

Beat information is treated as weak, local evidence.  The helpers never snap
all words to a grid and they refuse to act when the estimated tempo is sparse,
unstable, or ambiguous.  They are intentionally usable with only NumPy so the
alignment path can expose features before a learned rhythm model is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class BeatPoint:
    time_ms: float
    phase: float
    distance_ms: float

    def as_dict(self) -> dict[str, float]:
        return {
            "time_ms": self.time_ms,
            "phase": self.phase,
            "distance_ms": self.distance_ms,
        }


@dataclass(frozen=True)
class BeatContext:
    """Track-level rhythm estimate with an auditable confidence."""

    tempo_bpm: float | None
    tempo_confidence: float
    beat_times_ms: tuple[float, ...]
    interval_ms: float | None
    stability: float
    source: str = "local_energy_onsets"

    @property
    def usable(self) -> bool:
        return (
            self.tempo_bpm is not None
            and self.tempo_confidence >= 0.55
            and self.stability >= 0.45
            and len(self.beat_times_ms) >= 3
        )

    def at(self, time_ms: float) -> dict[str, float | bool | None]:
        """Summarize the nearest local beat without prescribing a correction."""
        if not self.beat_times_ms:
            return {
                "tempo_bpm": self.tempo_bpm,
                "tempo_confidence": self.tempo_confidence,
                "stability": self.stability,
                "phase": 0.0,
                "distance_ms": float("inf"),
                "uncertainty_ms": 500.0,
                "usable": False,
            }
        beats = np.asarray(self.beat_times_ms, dtype=np.float64)
        index = int(np.argmin(np.abs(beats - float(time_ms))))
        nearest = float(beats[index])
        interval = float(self.interval_ms or 500.0)
        relative = (float(time_ms) - nearest) / max(interval, 1.0)
        phase = relative % 1.0
        phase = min(phase, 1.0 - phase)
        return {
            "tempo_bpm": self.tempo_bpm,
            "tempo_confidence": self.tempo_confidence,
            "stability": self.stability,
            "phase": phase,
            "distance_ms": abs(float(time_ms) - nearest),
            "signed_distance_ms": float(time_ms) - nearest,
            "uncertainty_ms": max(10.0, (1.0 - self.tempo_confidence) * interval),
            "usable": self.usable,
        }


def _mono(waveform: Any) -> np.ndarray:
    audio = waveform.detach().cpu().float().numpy() if hasattr(waveform, "detach") else np.asarray(waveform)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=0)
    return audio.reshape(-1)


def _onset_times_ms(audio: np.ndarray, sample_rate: int, frame_ms: int = 10) -> np.ndarray:
    hop = max(1, int(sample_rate * frame_ms / 1000))
    usable = (len(audio) // hop) * hop
    if usable < hop * 4:
        return np.zeros(0, dtype=np.float64)
    frames = audio[:usable].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(rms.max())
    if peak <= 0:
        return np.zeros(0, dtype=np.float64)
    envelope = rms / peak
    voiced = envelope > max(0.04, float(np.percentile(envelope, 60)) * 0.35)
    rising = voiced & ~np.concatenate(([False], voiced[:-1]))
    indices = np.flatnonzero(rising)
    return indices.astype(np.float64) * frame_ms


def estimate_beat_context(waveform: Any, sample_rate: int = 16000) -> BeatContext:
    """Estimate a conservative local beat grid from vocal/mix energy onsets.

    This is a feature extractor, not a beat tracker claim.  It returns low
    confidence for sparse or irregular audio so downstream code can leave the
    boundaries untouched.
    """
    onset_ms = _onset_times_ms(_mono(waveform), sample_rate)
    if onset_ms.size < 3:
        return BeatContext(None, 0.0, tuple(float(x) for x in onset_ms), None, 0.0)
    intervals = np.diff(onset_ms)
    intervals = intervals[(intervals >= 180.0) & (intervals <= 1200.0)]
    if intervals.size < 2:
        return BeatContext(None, 0.15, tuple(float(x) for x in onset_ms), None, 0.1)
    median = float(np.median(intervals))
    cv = float(np.std(intervals) / max(median, 1.0))
    # Energy onsets are often subdivisions, so fold plausible 2x/0.5x values
    # into a musical tempo range without pretending to know the meter.
    tempo = 60000.0 / median
    while tempo < 60.0:
        tempo *= 2.0
    while tempo > 220.0:
        tempo *= 0.5
    stability = max(0.0, min(1.0, 1.0 - cv))
    count_confidence = min(1.0, intervals.size / 8.0)
    confidence = stability * count_confidence
    if confidence < 0.35:
        return BeatContext(None, confidence, tuple(float(x) for x in onset_ms), median, stability)

    # Use a regular grid only when the observed interval is stable enough.  The
    # original onset positions remain useful as the first candidates.
    first = float(onset_ms[0])
    last = float(onset_ms[-1])
    grid = np.arange(first, last + median * 0.5, median, dtype=np.float64)
    return BeatContext(
        tempo_bpm=tempo,
        tempo_confidence=confidence,
        beat_times_ms=tuple(float(x) for x in grid),
        interval_ms=median,
        stability=stability,
    )


class BeatAwareRefinementHook:
    """Apply a weak beat prior to boundaries near a confident beat.

    ``strength`` is a fraction of the distance to the nearest beat.  A value of
    zero is a feature-only mode and never changes timings.
    """

    def __init__(self, *, strength: float = 0.15, max_shift_ms: float = 30.0) -> None:
        self.strength = max(0.0, min(1.0, float(strength)))
        self.max_shift_ms = max(0.0, float(max_shift_ms))

    def refine(
        self,
        timings: Sequence[Mapping[str, Any]],
        context: BeatContext,
    ) -> list[dict[str, Any]]:
        if not timings or not context.usable or self.strength <= 0:
            return [dict(timing) for timing in timings]
        interval = float(context.interval_ms or 500.0)
        output: list[dict[str, Any]] = []
        for index, raw in enumerate(timings):
            row = dict(raw)
            start = float(row.get("start_ms", 0.0))
            info = context.at(start)
            # Only use a beat that is already a plausible explanation.  This is
            # deliberately not a nearest-beat snap for off-beat words.
            phase = float(info["phase"] or 0.0)
            if phase <= 0.18 and float(info["distance_ms"]) <= interval * 0.18:
                nearest_delta = -float(info["signed_distance_ms"])
                shift = max(-self.max_shift_ms, min(self.max_shift_ms, nearest_delta * self.strength))
                candidate = int(round(start + shift))
                lower = int(output[-1].get("start_ms", 0)) + 1 if output else 0
                upper = int(timings[index + 1].get("start_ms", candidate + 1)) if index + 1 < len(timings) else candidate + 1
                if lower <= candidate < max(lower + 1, upper):
                    row["start_ms"] = candidate
                    row["end_ms"] = max(candidate, int(row.get("end_ms", candidate)))
                    row["beat_refinement_delta_ms"] = candidate - int(round(start))
                    row["beat_prior_used"] = True
            row.setdefault("beat_context", info)
            output.append(row)
        return output


def apply_beat_prior(
    timings: Sequence[Mapping[str, Any]],
    context: BeatContext,
    *,
    strength: float = 0.15,
    max_shift_ms: float = 30.0,
) -> list[dict[str, Any]]:
    """Convenience hook for pipeline/refiner integrations."""
    return BeatAwareRefinementHook(
        strength=strength,
        max_shift_ms=max_shift_ms,
    ).refine(timings, context)
