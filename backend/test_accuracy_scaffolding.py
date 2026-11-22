from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))


def _pulse_audio(*, seconds: float = 4.0, pulse_ms: list[int] | None = None) -> np.ndarray:
    sample_rate = 1000
    audio = np.zeros(int(seconds * sample_rate), dtype=np.float32)
    for start_ms in pulse_ms or [0, 500, 1000, 1500, 2000, 2500, 3000, 3500]:
        start = max(0, start_ms)
        audio[start : min(len(audio), start + 100)] = 1.0
    return audio


def test_unfitted_calibrator_is_conservative_and_provenanced():
    from ttml_fixer.services.calibration import BoundaryCalibrator

    prediction = BoundaryCalibrator().predict({"score": 0.99})
    assert prediction.calibrated is False
    assert prediction.provenance == "unfitted_heuristic_prior"
    assert prediction.confidence <= 0.65
    assert prediction.uncertainty_ms > 0


def test_empirical_calibrator_learns_reliability_bins_from_labels():
    from ttml_fixer.services.calibration import BoundaryCalibrator

    samples = [
        {"score": 0.1, "error_ms": 300},
        {"score": 0.2, "error_ms": 220},
        {"score": 0.8, "error_ms": 20},
        {"score": 0.9, "error_ms": 30},
    ]
    calibrator = BoundaryCalibrator(bins=2).fit(samples)
    low = calibrator.predict({"score": 0.15})
    high = calibrator.predict({"score": 0.85})
    assert calibrator.is_fitted
    assert high.expected_error_ms < low.expected_error_ms
    assert high.probability_within_100_ms > low.probability_within_100_ms
    assert high.provenance == "empirical_reliability_bins"


def test_uncertainty_propagates_disagreement_and_local_ambiguity():
    from ttml_fixer.services.calibration import annotate_timings, propagate_uncertainty

    clear = propagate_uncertainty(expected_error_ms=30, disagreement_ms=0)
    disputed = propagate_uncertainty(expected_error_ms=30, disagreement_ms=500, onset_distance_ms=80)
    assert disputed > clear

    annotated = annotate_timings(
        [{"word": "hello", "start_ms": 100, "end_ms": 250}],
        secondary=[{"word": "hello", "start_ms": 180, "end_ms": 300, "score": 0.4}],
    )[0]
    assert annotated["uncertainty_ms"] > 0
    assert "uncertainty_fallback" in annotated["source_experts"]
    assert annotated["calibration"]["calibrated"] is False


def test_local_tempo_estimate_is_a_weak_feature_and_hook_not_a_snap():
    from ttml_fixer.services.beat_refiner import (
        BeatContext,
        apply_beat_prior,
        estimate_beat_context,
    )

    context = estimate_beat_context(_pulse_audio(), 1000)
    assert context.tempo_bpm is not None
    assert abs(context.tempo_bpm - 120) < 1
    assert context.usable

    manual = BeatContext(120, 0.95, (0.0, 500.0, 1000.0), 500.0, 0.95)
    rows = [
        {"word": "near", "start_ms": 520, "end_ms": 650},
        {"word": "off", "start_ms": 800, "end_ms": 930},
    ]
    refined = apply_beat_prior(rows, manual, strength=0.2, max_shift_ms=30)
    assert abs(refined[0]["start_ms"] - 520) <= 30
    assert refined[0].get("beat_prior_used") is True
    assert refined[1]["start_ms"] == 800


def test_deterministic_refiner_uses_10ms_energy_edges_and_preserves_order():
    from ttml_fixer.services.boundary_refiner import DeterministicBoundaryRefiner

    audio = _pulse_audio(seconds=1.5, pulse_ms=[200, 700])
    timings = [{"word": "one", "start_ms": 240, "end_ms": 440}]
    refined = DeterministicBoundaryRefiner(max_shift_ms=100).refine(timings, audio, 1000)
    assert refined[0]["start_ms"] % 10 == 0
    assert refined[0]["end_ms"] >= refined[0]["start_ms"]
    assert refined[0]["start_ms"] <= 240
    assert refined[0]["boundary_refiner"] == "deterministic_energy_10ms"
    assert refined[0]["boundary_refinement"]["trained"] is False


def test_trainable_refiner_interface_can_fit_and_refine_without_claiming_model_accuracy():
    from ttml_fixer.services.boundary_refiner import TrainableBoundaryRefiner

    class Predictor:
        def __init__(self):
            self.fit_called = False

        def fit(self, features, targets):
            self.fit_called = True

        def predict(self, features):
            return [
                {"start_delta_ms": -10, "end_delta_ms": 10, "uncertainty_ms": 25}
                for _ in features
            ]

    predictor = Predictor()
    refiner = TrainableBoundaryRefiner(predictor, max_shift_ms=30)
    refiner.fit([{"features": {"x": 1.0}, "target": {"start_delta_ms": 0.0}}])
    output = refiner.refine(
        [{"word": "x", "start_ms": 200, "end_ms": 400}],
        np.ones(1000, dtype=np.float32),
        1000,
    )
    assert predictor.fit_called
    assert refiner.trained
    assert output[0]["boundary_refiner_status"] == "trained"
    assert output[0]["boundary_refinement"]["trained"] is True
    assert "trainable_10ms_refiner" in output[0]["source_experts"]


def test_trainable_refiner_falls_back_when_predictor_fails():
    from ttml_fixer.services.boundary_refiner import TrainableBoundaryRefiner

    def broken(_features):
        raise RuntimeError("no checkpoint")

    refiner = TrainableBoundaryRefiner(broken)
    output = refiner.refine(
        [{"word": "x", "start_ms": 200, "end_ms": 400}],
        np.zeros(1000, dtype=np.float32),
        1000,
    )
    assert refiner.trained is False
    assert output[0]["boundary_refiner_status"] == "predictor_failed_fallback"
    assert "deterministic_10ms_fallback" in output[0]["source_experts"]
