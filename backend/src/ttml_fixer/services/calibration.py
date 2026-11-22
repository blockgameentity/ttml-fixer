"""Calibration and uncertainty utilities for boundary-level alignment.

The aligners expose useful evidence, but their raw scores are not probabilities.
This module keeps the calibration layer small and dependency-free so it can be
used today with a deterministic fallback and replaced by an isotonic, logistic,
or tree model once rights-cleared development labels exist.

No function in this module claims trained-model accuracy.  An unfitted
:class:`BoundaryCalibrator` deliberately caps its confidence and labels its
provenance as heuristic.

Fitted-state handling is frozen and versioned (R6.7): the required path adds
no new fitting, and :meth:`BoundaryCalibrator.state_fingerprint` exposes a
deterministic identity for cache-key construction (ROADMAP §4.2).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import exp, isfinite, sqrt
from typing import Any

#: Version of the frozen calibration-state identity (R6.7).
CALIBRATION_STATE_VERSION = 1


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if isfinite(result) else default


def _sigmoid(value: float) -> float:
    value = max(-60.0, min(60.0, value))
    return 1.0 / (1.0 + exp(-value))


@dataclass(frozen=True)
class CalibrationPrediction:
    """Calibrated evidence for one boundary candidate."""

    confidence: float
    expected_error_ms: float
    uncertainty_ms: float
    probability_within_50_ms: float
    probability_within_100_ms: float
    probability_within_200_ms: float
    calibrated: bool
    provenance: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "confidence": self.confidence,
            "expected_error_ms": self.expected_error_ms,
            "uncertainty_ms": self.uncertainty_ms,
            "probability_within_50_ms": self.probability_within_50_ms,
            "probability_within_100_ms": self.probability_within_100_ms,
            "probability_within_200_ms": self.probability_within_200_ms,
            "calibrated": self.calibrated,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class _CalibrationBin:
    mean_raw_confidence: float
    expected_error_ms: float
    within_50: float
    within_100: float
    within_200: float
    count: int


class BoundaryCalibrator:
    """A lightweight empirical boundary calibrator.

    ``fit`` accepts rows containing a raw ``score`` or ``raw_confidence`` and an
    ``error_ms``/``abs_error_ms`` label.  It stores reliability bins rather than
    a heavyweight model, which makes it deterministic, serialisation-friendly,
    and useful as a scaffold for a future isotonic or logistic calibrator.
    """

    def __init__(self, bins: int = 10, *, confidence_cap: float = 0.65) -> None:
        self.bins = max(2, int(bins))
        self.confidence_cap = _clamp(confidence_cap)
        self._calibration_bins: list[_CalibrationBin] = []
        self._global: _CalibrationBin | None = None

    @property
    def is_fitted(self) -> bool:
        return bool(self._calibration_bins)

    def state_fingerprint(self) -> dict[str, Any]:
        """Frozen, versioned identity of this calibrator's state (R6.7).

        Results computed under different calibration state must not share
        cache entries (ROADMAP §4.2), so cache-key construction fingerprints
        the fitted state. This only *reports* state — it never fits anything.
        """
        state = repr((self._calibration_bins, self._global))
        return {
            "version": CALIBRATION_STATE_VERSION,
            "fitted": self.is_fitted,
            "bins": self.bins,
            "confidence_cap": self.confidence_cap,
            "state_digest": hashlib.sha256(state.encode("utf-8")).hexdigest(),
        }

    def fit(self, samples: Sequence[Mapping[str, Any]]) -> BoundaryCalibrator:
        """Fit reliability bins from development labels.

        Rows without a finite error are ignored.  This method is intentionally
        explicit about requiring labels: model scores alone cannot establish
        calibration.
        """
        rows: list[tuple[float, float]] = []
        for sample in samples:
            raw = sample.get("raw_confidence", sample.get("score"))
            if raw is None:
                continue
            error = sample.get("abs_error_ms", sample.get("error_ms"))
            if error is None:
                continue
            raw_value = _clamp(_finite(raw))
            error_value = max(0.0, _finite(error, default=float("nan")))
            if not isfinite(error_value):
                continue
            rows.append((raw_value, error_value))

        self._calibration_bins = []
        self._global = None
        if not rows:
            return self

        def stats(group: list[tuple[float, float]]) -> _CalibrationBin:
            confidence = sum(raw for raw, _ in group) / len(group)
            errors = [error for _, error in group]
            return _CalibrationBin(
                mean_raw_confidence=confidence,
                expected_error_ms=sum(errors) / len(errors),
                within_50=sum(error <= 50 for error in errors) / len(errors),
                within_100=sum(error <= 100 for error in errors) / len(errors),
                within_200=sum(error <= 200 for error in errors) / len(errors),
                count=len(group),
            )

        self._global = stats(rows)
        ordered = sorted(rows, key=lambda row: row[0])
        bin_count = min(self.bins, len(ordered))
        for i in range(bin_count):
            start = (i * len(ordered)) // bin_count
            end = ((i + 1) * len(ordered)) // bin_count
            if end > start:
                self._calibration_bins.append(stats(ordered[start:end]))
        return self

    def predict(self, features: Mapping[str, Any] | None = None) -> CalibrationPrediction:
        """Return calibrated probabilities or an explicitly capped fallback."""
        features = features or {}
        raw = features.get("raw_confidence", features.get("score"))
        raw_confidence = _clamp(_finite(raw, default=0.0)) if raw is not None else 0.0
        disagreement = max(0.0, _finite(features.get("disagreement_ms")))
        onset_distance = max(0.0, _finite(features.get("onset_distance_ms")))
        beat_penalty = max(0.0, _finite(features.get("beat_uncertainty_ms")))

        if self._calibration_bins:
            bucket = min(
                self._calibration_bins,
                key=lambda item: abs(item.mean_raw_confidence - raw_confidence),
            )
            expected = bucket.expected_error_ms
            within_50 = bucket.within_50
            within_100 = bucket.within_100
            within_200 = bucket.within_200
            provenance = "empirical_reliability_bins"
            calibrated = True
        else:
            # Conservative prior only.  It is useful for routing and triage but
            # is not a claim that the raw score is a probability.
            expected = (
                35.0
                + 220.0 * (1.0 - raw_confidence)
                + 0.35 * disagreement
                + 0.20 * onset_distance
                + 0.15 * beat_penalty
            )
            within_50 = _sigmoid((50.0 - expected) / max(20.0, expected * 0.30))
            within_100 = _sigmoid((100.0 - expected) / max(25.0, expected * 0.30))
            within_200 = _sigmoid((200.0 - expected) / max(35.0, expected * 0.30))
            provenance = "unfitted_heuristic_prior"
            calibrated = False

        confidence = _clamp(within_100)
        if not calibrated:
            confidence = min(confidence, self.confidence_cap)
        uncertainty = max(10.0, expected * (1.15 if calibrated else 1.35))
        return CalibrationPrediction(
            confidence=confidence,
            expected_error_ms=max(0.0, expected),
            uncertainty_ms=uncertainty,
            probability_within_50_ms=_clamp(within_50),
            probability_within_100_ms=_clamp(within_100),
            probability_within_200_ms=_clamp(within_200),
            calibrated=calibrated,
            provenance=provenance,
        )


def boundary_features(
    timing: Mapping[str, Any],
    *,
    secondary: Mapping[str, Any] | None = None,
    previous: Mapping[str, Any] | None = None,
    following: Mapping[str, Any] | None = None,
    beat: Mapping[str, Any] | None = None,
    onset_distance_ms: float | None = None,
) -> dict[str, Any]:
    """Build auditable features for a boundary calibrator."""
    secondary = secondary or {}
    if secondary.get("ctc_abstained"):
        # An explicitly abstained cross-check (R6.5) provides no evidence:
        # fall back to the primary row instead of penalizing a word with the
        # absence of a fake pronunciation score.
        secondary = {}
    start = _finite(timing.get("start_ms"))
    end = _finite(timing.get("end_ms"), start)
    ctc_start = _finite(secondary.get("start_ms"), start)
    ctc_end = _finite(secondary.get("end_ms"), end)
    raw_confidence = secondary.get("score")
    if raw_confidence is None:
        # Missing or abstained cross-check score falls back to the primary
        # row's own confidence (never a fabricated zero).
        raw_confidence = timing.get("confidence", 0.0)
    features: dict[str, Any] = {
        "raw_confidence": raw_confidence,
        "disagreement_ms": (abs(start - ctc_start) + abs(end - ctc_end)) / 2.0,
        "word_length": len(str(timing.get("word", ""))),
        "duration_ms": max(0.0, end - start),
    }
    if previous is not None:
        features["preceding_gap_ms"] = max(0.0, start - _finite(previous.get("end_ms")))
    if following is not None:
        features["following_gap_ms"] = max(0.0, _finite(following.get("start_ms")) - end)
    if beat:
        features.update(
            {
                "beat_phase": _finite(beat.get("phase")),
                "beat_distance_ms": abs(_finite(beat.get("distance_ms"))),
                "beat_uncertainty_ms": max(0.0, _finite(beat.get("uncertainty_ms"))),
                "tempo_confidence": _clamp(_finite(beat.get("tempo_confidence"))),
            }
        )
    if onset_distance_ms is not None:
        features["onset_distance_ms"] = abs(float(onset_distance_ms))
    return features


def uncertainty_components(
    *,
    base_uncertainty_ms: float | None = None,
    expected_error_ms: float | None = None,
    disagreement_ms: float = 0.0,
    onset_distance_ms: float = 0.0,
    beat_uncertainty_ms: float = 0.0,
    stability: float | None = None,
) -> dict[str, float]:
    """Return named uncertainty contributions for provenance and diagnostics."""
    components: dict[str, float] = {}
    if base_uncertainty_ms is not None:
        components["prior"] = max(0.0, _finite(base_uncertainty_ms))
    if expected_error_ms is not None:
        components["calibrated_error"] = max(0.0, _finite(expected_error_ms))
    components["expert_disagreement"] = max(0.0, _finite(disagreement_ms)) * 0.50
    components["onset_distance"] = max(0.0, _finite(onset_distance_ms)) * 0.35
    components["beat_context"] = max(0.0, _finite(beat_uncertainty_ms)) * 0.25
    if stability is not None:
        components["instability"] = max(0.0, 1.0 - _clamp(_finite(stability))) * 80.0
    return {key: value for key, value in components.items() if value > 0.0}


def propagate_uncertainty(**kwargs: Any) -> float:
    """Combine expert disagreement and local evidence into one uncertainty.

    The result is a conservative root-sum-square of independent evidence plus a
    small correlated-error allowance.  It is an uncertainty estimate, not a
    confidence guarantee, and remains usable before a calibrator is trained.
    """
    components = uncertainty_components(**kwargs)
    if not components:
        return 120.0
    values = list(components.values())
    rss = sqrt(sum(value * value for value in values))
    correlated = 0.10 * sum(values)
    return max(10.0, rss + correlated)


def annotate_timings(
    timings: Sequence[Mapping[str, Any]],
    *,
    secondary: Sequence[Mapping[str, Any]] | None = None,
    calibrator: BoundaryCalibrator | None = None,
    beat_contexts: Sequence[Mapping[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    """Attach confidence, uncertainty, and provenance without moving boundaries."""
    calibrator = calibrator or BoundaryCalibrator()
    secondary = secondary or []
    beat_contexts = beat_contexts or []
    output: list[dict[str, Any]] = []
    for index, raw in enumerate(timings):
        previous = timings[index - 1] if index else None
        following = timings[index + 1] if index + 1 < len(timings) else None
        other = secondary[index] if index < len(secondary) else None
        beat = beat_contexts[index] if index < len(beat_contexts) else None
        features = boundary_features(
            raw,
            secondary=other,
            previous=previous,
            following=following,
            beat=beat,
        )
        prediction = calibrator.predict(features)
        disagreement = _finite(features.get("disagreement_ms"))
        existing_confidence = raw.get("confidence")
        confidence = prediction.confidence
        if existing_confidence is not None:
            confidence = min(confidence, _clamp(_finite(existing_confidence)))
        components = uncertainty_components(
            base_uncertainty_ms=raw.get("uncertainty_ms"),
            expected_error_ms=prediction.expected_error_ms,
            disagreement_ms=disagreement,
            beat_uncertainty_ms=features.get("beat_uncertainty_ms", 0.0),
        )
        sources = [str(source) for source in raw.get("source_experts", []) if source]
        source = "calibrated_boundary" if prediction.calibrated else "uncertainty_fallback"
        if source not in sources:
            sources.append(source)
        row = {
            **dict(raw),
            "confidence": confidence,
            "uncertainty_ms": propagate_uncertainty(
                base_uncertainty_ms=components.get("prior"),
                expected_error_ms=components.get("calibrated_error"),
                disagreement_ms=disagreement,
                beat_uncertainty_ms=features.get("beat_uncertainty_ms", 0.0),
            ),
            "source_experts": sources,
            "calibration": prediction.as_dict(),
        }
        output.append(row)
    return output


def fuse_calibrated_timings(
    primary: Sequence[Mapping[str, Any]],
    secondary: Sequence[Mapping[str, Any]],
    *,
    calibrator: BoundaryCalibrator | None = None,
) -> list[dict[str, Any]]:
    """Fuse experts using expected error while preserving rich metadata.

    This is an opt-in replacement for a fixed linear blend.  With an unfitted
    calibrator it is still conservative and clearly marked heuristic.
    """
    if len(primary) != len(secondary):
        return [dict(row) for row in primary]
    calibrator = calibrator or BoundaryCalibrator()
    fused: list[dict[str, Any]] = []
    for a, b in zip(primary, secondary, strict=True):
        if b.get("ctc_abstained") or b.get("start_ms") is None:
            # No trustworthy secondary evidence (R6.5): keep primary verbatim.
            fused.append({**dict(a), "ctc_abstained": True})
            continue
        features = boundary_features(a, secondary=b)
        prediction = calibrator.predict(features)
        primary_error = max(10.0, _finite(a.get("uncertainty_ms"), 90.0))
        secondary_error = max(10.0, prediction.expected_error_ms)
        primary_weight = secondary_error / (primary_error + secondary_error)
        row = {
            **dict(a),
            "start_ms": int(round(primary_weight * _finite(a.get("start_ms")) + (1.0 - primary_weight) * _finite(b.get("start_ms")))),
            "end_ms": int(round(primary_weight * _finite(a.get("end_ms")) + (1.0 - primary_weight) * _finite(b.get("end_ms")))),
            "fusion_weight_primary": primary_weight,
        }
        row = annotate_timings([row], secondary=[b], calibrator=calibrator)[0]
        sources = list(row.get("source_experts", []))
        for source in ("primary_aligner", "ctc_aligner"):
            if source not in sources:
                sources.append(source)
        row["source_experts"] = sources
        fused.append(row)
    return fused
