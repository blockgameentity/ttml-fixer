"""10 ms boundary refinement interfaces.

The production aligner currently has coarse model boundaries and optional onset
snapping.  This module provides a stable interface for a future trainable local
singing model while shipping a deterministic, feature-based fallback today.
The fallback is intentionally conservative and reports its provenance rather
than pretending to be trained-model accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

FRAME_MS = 10


def _audio_array(waveform: Any) -> np.ndarray:
    audio = (
        waveform.detach().cpu().float().numpy()
        if hasattr(waveform, "detach")
        else np.asarray(waveform)
    )
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=0)
    return audio.reshape(-1)


def _envelope(waveform: Any, sample_rate: int) -> np.ndarray:
    audio = _audio_array(waveform)
    hop = max(1, int(sample_rate * FRAME_MS / 1000))
    usable = len(audio) // hop * hop
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[:usable].reshape(-1, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(rms.max()) if rms.size else 0.0
    return (rms / peak).astype(np.float32) if peak > 0 else rms.astype(np.float32)


def _append_source(row: dict[str, Any], source: str) -> None:
    sources = [str(item) for item in row.get("source_experts", []) if item]
    if source not in sources:
        sources.append(source)
    row["source_experts"] = sources


def _safe_delta(value: Any, limit_ms: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not isfinite(value):
        return 0.0
    return max(-limit_ms, min(limit_ms, value))


def _best_transition(
    envelope: np.ndarray, target_frame: int, *, rising: bool, radius: int
) -> tuple[int, float] | None:
    if envelope.size < 2:
        return None
    lo = max(1, target_frame - radius)
    hi = min(envelope.size - 1, target_frame + radius + 1)
    if hi <= lo:
        return None
    if rising:
        values = envelope[lo:hi] - envelope[lo - 1 : hi - 1]
    else:
        values = envelope[lo - 1 : hi - 1] - envelope[lo:hi]
    if values.size == 0:
        return None
    # A transition must have a meaningful local change.  The small envelope
    # term prefers a real voiced edge over a one-frame numerical blip.
    scores = values + 0.05 * envelope[lo:hi]
    index = int(np.argmax(scores))
    prominence = float(scores[index])
    if prominence <= 0.02:
        return None
    return lo + index, max(0.0, min(1.0, prominence / 0.6))


@dataclass(frozen=True)
class BoundaryRefinementFeatures:
    """Compact local features exposed to trainable predictors."""

    start_ms: float
    end_ms: float
    duration_ms: float
    energy_before: float
    energy_at_start: float
    energy_after_end: float
    start_rise: float
    end_fall: float

    def as_dict(self) -> dict[str, float]:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": self.duration_ms,
            "energy_before": self.energy_before,
            "energy_at_start": self.energy_at_start,
            "energy_after_end": self.energy_after_end,
            "start_rise": self.start_rise,
            "end_fall": self.end_fall,
        }


class BoundaryPredictor(Protocol):
    """Protocol for a trainable model adapter.

    Predictors may return mappings with ``start_delta_ms`` and
    ``end_delta_ms``.  A real implementation can wrap a PyTorch module,
    sklearn model, or remote inference service without changing the aligner.
    """

    def predict(self, features: Sequence[Mapping[str, float]]) -> Sequence[Mapping[str, Any]]: ...

    def fit(
        self, features: Sequence[Mapping[str, float]], targets: Sequence[Mapping[str, float]]
    ) -> Any: ...


class BoundaryRefiner(Protocol):
    resolution_ms: int

    def refine(
        self,
        timings: Sequence[Mapping[str, Any]],
        waveform: Any,
        sample_rate: int,
    ) -> list[dict[str, Any]]: ...


class DeterministicBoundaryRefiner:
    """Conservative 10 ms fallback based on local energy transitions."""

    resolution_ms = FRAME_MS

    def __init__(self, *, max_shift_ms: float = 120.0) -> None:
        self.max_shift_ms = max(0.0, float(max_shift_ms))

    def _features(
        self, timing: Mapping[str, Any], envelope: np.ndarray
    ) -> BoundaryRefinementFeatures:
        start = float(timing.get("start_ms", 0.0))
        end = max(start, float(timing.get("end_ms", start)))
        start_frame = (
            max(0, min(len(envelope) - 1, int(round(start / FRAME_MS)))) if envelope.size else 0
        )
        end_frame = (
            max(0, min(len(envelope) - 1, int(round(end / FRAME_MS)))) if envelope.size else 0
        )
        before = float(envelope[start_frame - 1]) if start_frame > 0 and envelope.size else 0.0
        at_start = float(envelope[start_frame]) if envelope.size else 0.0
        after_end = float(envelope[end_frame]) if envelope.size else 0.0
        after_next = (
            float(envelope[min(len(envelope) - 1, end_frame + 1)]) if envelope.size else 0.0
        )
        return BoundaryRefinementFeatures(
            start_ms=start,
            end_ms=end,
            duration_ms=end - start,
            energy_before=before,
            energy_at_start=at_start,
            energy_after_end=after_next,
            start_rise=max(0.0, at_start - before),
            end_fall=max(0.0, after_end - after_next),
        )

    def refine(
        self,
        timings: Sequence[Mapping[str, Any]],
        waveform: Any,
        sample_rate: int,
    ) -> list[dict[str, Any]]:
        if not timings:
            return []
        envelope = _envelope(waveform, sample_rate)
        if envelope.size < 2:
            return [dict(timing) for timing in timings]
        radius = max(1, int(round(self.max_shift_ms / FRAME_MS)))
        output: list[dict[str, Any]] = []
        for index, timing in enumerate(timings):
            row = dict(timing)
            features = self._features(timing, envelope)
            start_frame = int(round(features.start_ms / FRAME_MS))
            end_frame = int(round(features.end_ms / FRAME_MS))
            start_candidate = _best_transition(envelope, start_frame, rising=True, radius=radius)
            end_candidate = _best_transition(envelope, end_frame, rising=False, radius=radius)
            start_delta = 0.0
            end_delta = 0.0
            start_quality = 0.0
            end_quality = 0.0
            if start_candidate is not None:
                candidate_frame, start_quality = start_candidate
                candidate = candidate_frame * FRAME_MS
                start_delta = candidate - features.start_ms
                lower = int(output[-1].get("start_ms", 0)) + 1 if output else 0
                upper = (
                    int(timings[index + 1].get("start_ms", candidate + 1))
                    if index + 1 < len(timings)
                    else int(candidate + self.max_shift_ms + 1)
                )
                if abs(start_delta) <= self.max_shift_ms and lower <= candidate < max(
                    lower + 1, upper
                ):
                    row["start_ms"] = int(candidate)
            if end_candidate is not None:
                candidate_frame, end_quality = end_candidate
                candidate = candidate_frame * FRAME_MS
                end_delta = candidate - features.end_ms
                candidate = max(float(row.get("start_ms", features.start_ms)) + 1.0, candidate)
                if abs(end_delta) <= self.max_shift_ms:
                    row["end_ms"] = int(candidate)
            if start_delta or end_delta:
                row["boundary_refiner"] = "deterministic_energy_10ms"
                row["boundary_refinement"] = {
                    "resolution_ms": FRAME_MS,
                    "start_delta_ms": int(round(start_delta)),
                    "end_delta_ms": int(round(end_delta)),
                    "start_evidence": round(start_quality, 4),
                    "end_evidence": round(end_quality, 4),
                    "trained": False,
                }
                _append_source(row, "deterministic_10ms_refiner")
                old_uncertainty = float(row.get("uncertainty_ms", 120.0))
                evidence = max(start_quality, end_quality)
                row["uncertainty_ms"] = max(10.0, old_uncertainty * (1.0 - 0.20 * evidence))
            output.append(row)
        # Use the project's global legal projection when available.  Importing
        # lazily avoids a module cycle at import time.
        try:
            from .aligner import project_timings

            total_ms = int(round(len(_audio_array(waveform)) / sample_rate * 1000))
            return project_timings(output, total_ms)
        except Exception:
            return output


class TrainableBoundaryRefiner:
    """Trainable/refinable adapter with a deterministic fallback.

    ``predictor`` is optional.  If it is absent or fails validation, the
    deterministic refiner runs and marks the output as degraded.  This keeps
    model integration actionable without fabricating a trained checkpoint.
    """

    resolution_ms = FRAME_MS

    def __init__(
        self,
        predictor: BoundaryPredictor
        | Callable[[Sequence[Mapping[str, float]]], Sequence[Mapping[str, Any]]]
        | None = None,
        *,
        fallback: BoundaryRefiner | None = None,
        max_shift_ms: float = 120.0,
    ) -> None:
        self.predictor = predictor
        self.fallback = fallback or DeterministicBoundaryRefiner(max_shift_ms=max_shift_ms)
        self.max_shift_ms = max(0.0, float(max_shift_ms))
        self.last_status = "unfitted_fallback"

    @property
    def trained(self) -> bool:
        return self.predictor is not None and self.last_status == "trained"

    def fit(
        self,
        examples: Sequence[Mapping[str, Any]],
    ) -> "TrainableBoundaryRefiner":
        """Fit the wrapped predictor on caller-supplied labeled examples."""
        if self.predictor is None or not hasattr(self.predictor, "fit"):
            raise RuntimeError(
                "No trainable predictor is configured; provide a predictor with fit()."
            )
        features = [dict(example.get("features", {})) for example in examples]
        targets = [dict(example.get("target", {})) for example in examples]
        self.predictor.fit(features, targets)  # type: ignore[attr-defined]
        self.last_status = "trained"
        return self

    def _feature_rows(
        self, timings: Sequence[Mapping[str, Any]], waveform: Any, sample_rate: int
    ) -> list[dict[str, float]]:
        envelope = _envelope(waveform, sample_rate)
        fallback = (
            self.fallback
            if isinstance(self.fallback, DeterministicBoundaryRefiner)
            else DeterministicBoundaryRefiner(max_shift_ms=self.max_shift_ms)
        )
        return [fallback._features(timing, envelope).as_dict() for timing in timings]

    def _fallback(
        self, timings: Sequence[Mapping[str, Any]], waveform: Any, sample_rate: int, reason: str
    ) -> list[dict[str, Any]]:
        output = self.fallback.refine(timings, waveform, sample_rate)
        for row in output:
            row.setdefault("boundary_refiner", "deterministic_energy_10ms")
            row["boundary_refiner_status"] = reason
            _append_source(row, "deterministic_10ms_fallback")
        self.last_status = reason
        return output

    def refine(
        self,
        timings: Sequence[Mapping[str, Any]],
        waveform: Any,
        sample_rate: int,
    ) -> list[dict[str, Any]]:
        if not timings:
            return []
        if self.predictor is None:
            return self._fallback(timings, waveform, sample_rate, "unfitted_fallback")
        try:
            features = self._feature_rows(timings, waveform, sample_rate)
            if hasattr(self.predictor, "predict"):
                predictions = self.predictor.predict(features)  # type: ignore[attr-defined]
            else:
                predictions = self.predictor(features)  # type: ignore[operator]
            predictions = list(predictions)
            if len(predictions) != len(timings):
                raise ValueError("boundary predictor returned the wrong number of rows")
            output: list[dict[str, Any]] = []
            for timing, prediction in zip(timings, predictions, strict=True):
                row = dict(timing)
                start_delta = _safe_delta(prediction.get("start_delta_ms", 0.0), self.max_shift_ms)
                end_delta = _safe_delta(prediction.get("end_delta_ms", 0.0), self.max_shift_ms)
                row["start_ms"] = int(round(float(row.get("start_ms", 0)) + start_delta))
                row["end_ms"] = max(
                    row["start_ms"] + 1,
                    int(round(float(row.get("end_ms", row["start_ms"])) + end_delta)),
                )
                row["boundary_refiner"] = "trainable_10ms_interface"
                row["boundary_refiner_status"] = "trained"
                row["boundary_refinement"] = {
                    "resolution_ms": FRAME_MS,
                    "start_delta_ms": int(round(start_delta)),
                    "end_delta_ms": int(round(end_delta)),
                    "trained": True,
                }
                if prediction.get("uncertainty_ms") is not None:
                    row["uncertainty_ms"] = max(10.0, float(prediction["uncertainty_ms"]))
                _append_source(row, "trainable_10ms_refiner")
                output.append(row)
            from .aligner import project_timings

            total_ms = int(round(len(_audio_array(waveform)) / sample_rate * 1000))
            self.last_status = "trained"
            return project_timings(output, total_ms)
        except Exception:
            return self._fallback(timings, waveform, sample_rate, "predictor_failed_fallback")


_default_refiner: TrainableBoundaryRefiner | None = None


def get_boundary_refiner() -> TrainableBoundaryRefiner:
    """Return the process-wide refiner, defaulting to the deterministic path."""
    global _default_refiner
    if _default_refiner is None:
        _default_refiner = TrainableBoundaryRefiner()
    return _default_refiner


def set_boundary_refiner(refiner: TrainableBoundaryRefiner | None) -> None:
    """Replace the singleton for tests or an explicitly configured model."""
    global _default_refiner
    _default_refiner = refiner
