"""Regression tests for the eval-v2 evaluator repairs (roadmap R1.4).

All records are generated locally and deterministically: valid, non-finite,
invalid-span, degenerate, duplicate-key, empty, and Unicode records.  No gold
dataset, songs, model weights, or network access are used.

Covered repairs:
- NaN/infinite values and invalid spans are rejected or classified explicitly,
  never silently aggregated.
- Duplicate record keys are detected and reported, never double-counted.
- Empty/invalid-only comparisons report explicitly unavailable/insufficient
  results instead of success or zero error; all output is strict JSON.
- Confidence evaluation is one named event: probability of |start error| being
  within an explicit, configurable window (default 200 ms), named by that
  window so within-100-ms and within-200-ms probabilities are never mixed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from eval_v2.compare import main as compare_main
from eval_v2.contracts import validate_annotation
from eval_v2.metrics import (
    boundary_metrics,
    classify_row,
    confidence_event_name,
    confidence_metrics,
    paired_bootstrap,
    paired_bootstrap_metric,
    prepare_rows,
)
from eval_v2.run import main as run_main
from eval_v2.schema import validate_prediction, validate_result

UNICODE_TOKENS = ["café", "こんにちは", "Москва", "مرحبا!", "λόγος–λόγος", "🎸 lyric"]
NON_FINITE_VALUES = (float("nan"), float("inf"), float("-inf"))


# ---------------------------------------------------------------------------
# Deterministic record generators
# ---------------------------------------------------------------------------

def gen_valid_word_rows(
    count: int,
    *,
    track_id: str = "t1",
    start_ms: float = 1000.0,
    error_ms: float = 0.0,
    token_offset: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(count):
        truth_start = start_ms + i * 500
        truth_end = truth_start + 300
        rows.append({
            "track_id": track_id,
            "word_index": i,
            "token": UNICODE_TOKENS[(i + token_offset) % len(UNICODE_TOKENS)],
            "truth_start_ms": truth_start,
            "truth_end_ms": truth_end,
            "pred_start_ms": truth_start + error_ms,
            "pred_end_ms": truth_end + error_ms,
        })
    return rows


def gen_unicode_rows() -> list[dict[str, Any]]:
    """Valid rows keyed by Unicode track ids with Unicode token metadata."""
    return [
        {**gen_valid_word_rows(1, track_id=f"歌-{index}", error_ms=10.0 * index)[0],
         "token": UNICODE_TOKENS[index]}
        for index in range(len(UNICODE_TOKENS))
    ]


def gen_non_finite_rows() -> list[dict[str, Any]]:
    """One row per non-finite value placed in each timing field."""
    rows: list[dict[str, Any]] = []
    for value_index, value in enumerate(NON_FINITE_VALUES):
        for field in ("truth_start_ms", "truth_end_ms", "pred_start_ms", "pred_end_ms"):
            row = gen_valid_word_rows(1, track_id=f"non-finite-{value_index}-{field}")[0]
            row[field] = value
            rows.append(row)
    return rows


def gen_invalid_span_rows() -> list[dict[str, Any]]:
    """End-before-start, negative, and out-of-range records."""
    rows: list[dict[str, Any]] = []

    truth_reversed = gen_valid_word_rows(1, track_id="span-truth")[0]
    truth_reversed["truth_start_ms"], truth_reversed["truth_end_ms"] = 200.0, 150.0
    rows.append(truth_reversed)

    pred_reversed = gen_valid_word_rows(1, track_id="span-pred")[0]
    pred_reversed["pred_start_ms"], pred_reversed["pred_end_ms"] = 200.0, 150.0
    rows.append(pred_reversed)

    negative_start = gen_valid_word_rows(1, track_id="neg-start")[0]
    negative_start["pred_start_ms"] = -5.0
    rows.append(negative_start)

    negative_end = gen_valid_word_rows(1, track_id="neg-end")[0]
    negative_end["truth_end_ms"] = -1.0
    rows.append(negative_end)

    out_of_range = {
        "track_id": "out-of-range",
        "word_index": 0,
        "truth_start_ms": 0.0,
        "truth_end_ms": 100.0,
        "pred_start_ms": 0.0,
        "pred_end_ms": 500.0,
        "duration_ms": 100.0,
    }
    rows.append(out_of_range)
    return rows


def gen_degenerate_rows() -> list[dict[str, Any]]:
    """Zero-length spans: valid (end == start) edge records."""
    rows: list[dict[str, Any]] = []

    zero_truth = gen_valid_word_rows(1, track_id="zero-truth")[0]
    zero_truth["truth_end_ms"] = zero_truth["truth_start_ms"]
    rows.append(zero_truth)

    zero_pred = gen_valid_word_rows(1, track_id="zero-pred")[0]
    zero_pred["pred_end_ms"] = zero_pred["pred_start_ms"]
    rows.append(zero_pred)

    zero_both = gen_valid_word_rows(1, track_id="zero-both")[0]
    zero_both["truth_end_ms"] = zero_both["truth_start_ms"]
    zero_both["pred_end_ms"] = zero_both["pred_start_ms"]
    rows.append(zero_both)
    return rows


def gen_duplicate_rows() -> list[dict[str, Any]]:
    """Two records sharing one record key with conflicting predictions."""
    first = gen_valid_word_rows(1, track_id="dup", error_ms=10.0)[0]
    second = dict(first)
    second["pred_start_ms"] = first["pred_start_ms"] + 100.0
    second["pred_end_ms"] = first["pred_end_ms"] + 100.0
    return [first, second]


def gen_empty_rows() -> list[dict[str, Any]]:
    return []


def gen_result_row(predictions: list[dict[str, Any]], line_predictions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema_version": "eval-v2",
        "run_id": "0" * 32,
        "tag": "generated",
        "created_at": "2026-01-01T00:00:00+00:00",
        "git": {"sha": "generated", "dirty": False, "dirty_diff_hash": "sha256:generated"},
        "environment": {
            "git": {"dirty_diff_hash": "sha256:generated"},
            "packages": {},
            "deterministic": {},
            "runtime": {},
            "models": {},
        },
        "config": {},
        "dataset": {"manifest_hash": "sha256:generated", "lock": {}},
        "metrics": {},
        "predictions": predictions,
    }
    if line_predictions is not None:
        row["line_predictions"] = line_predictions
    return row


def _strict_loads(text: str) -> Any:
    def _reject_constant(name: str) -> None:
        raise AssertionError(f"non-strict JSON constant in output: {name}")

    return json.loads(text, parse_constant=_reject_constant)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


# ---------------------------------------------------------------------------
# NaN/infinite values and invalid spans: reject or classify, never aggregate
# ---------------------------------------------------------------------------

def test_classify_row_categorizes_generated_invalid_records() -> None:
    for row in gen_valid_word_rows(3) + gen_unicode_rows() + gen_degenerate_rows():
        assert classify_row(row) is None
    assert [classify_row(row) for row in gen_non_finite_rows()] == ["non_finite"] * 12
    assert [classify_row(row) for row in gen_invalid_span_rows()] == [
        "end_before_start",
        "end_before_start",
        "negative_timestamp",
        "negative_timestamp",
        "out_of_range",
    ]
    assert classify_row({"truth_start_ms": 0}) == "missing_field"
    assert classify_row({"truth_start_ms": "abc", "truth_end_ms": 1, "pred_start_ms": 0, "pred_end_ms": 1}) == "non_numeric"
    assert classify_row("not an object") == "not_an_object"


def test_boundary_metrics_never_silently_aggregates_invalid_records() -> None:
    valid = gen_valid_word_rows(3, error_ms=10.0)
    rows = valid + gen_non_finite_rows() + gen_invalid_span_rows()
    metrics = boundary_metrics(rows)
    assert metrics["words"] == 3
    assert metrics["words_received"] == len(rows)
    assert metrics["mae_ms"] == 10.0
    assert metrics["rejected"]["non_finite"] == 12
    assert metrics["rejected"]["end_before_start"] == 2
    assert metrics["rejected"]["negative_timestamp"] == 2
    assert metrics["rejected"]["out_of_range"] == 1
    assert metrics["available"] is True
    _strict_loads(json.dumps(metrics))  # strict JSON: no NaN/Infinity literals


def test_schema_validation_rejects_non_finite_and_invalid_spans() -> None:
    row = gen_valid_word_rows(1)[0]
    assert validate_prediction(row) == []

    nan_row = dict(row, pred_start_ms=float("nan"))
    assert "word prediction field must be finite: pred_start_ms" in validate_prediction(nan_row)
    inf_row = dict(row, truth_end_ms="Infinity")
    assert "word prediction field must be finite: truth_end_ms" in validate_prediction(inf_row)
    bool_row = dict(row, truth_start_ms=True)
    assert "word prediction field must be numeric: truth_start_ms" in validate_prediction(bool_row)
    negative_row = dict(row, pred_end_ms=-1.0)
    assert "word prediction field must be non-negative: pred_end_ms" in validate_prediction(negative_row)
    reversed_row = dict(row, truth_start_ms=500.0, truth_end_ms=400.0)
    assert "word prediction truth_end_ms must be at least truth_start_ms" in validate_prediction(reversed_row)
    out_of_range_row = dict(row, duration_ms=10.0)
    assert any("out of range" in error for error in validate_prediction(out_of_range_row))
    index_row = dict(row, word_index="0")
    assert "word prediction field must be an integer: word_index" in validate_prediction(index_row)


def test_run_cli_rejects_non_finite_predictions(tmp_path: Path, capsys) -> None:
    words = tmp_path / "words.jsonl"
    output = tmp_path / "result.json"
    _write_jsonl(words, gen_valid_word_rows(1) + gen_non_finite_rows()[:1])
    assert run_main(["--tag", "generated", "--word-predictions", str(words), "--output", str(output)]) == 2
    assert "must be finite" in capsys.readouterr().err
    assert not output.exists()


def test_contracts_reject_non_finite_measurements() -> None:
    annotation = {
        "schema_version": "annotation-v1",
        "track_id": "track-1",
        "recording": {"source_item_id": "item-1", "audio_sha256": "sha256:audio", "duration_ms": "NaN"},
        "tokens": [
            {"index": 0, "display_text": "hello", "state": "sung", "layer": "lead", "start_ms": float("inf"), "end_ms": 300},
        ],
        "lines": [{"index": 0, "token_indices": [0], "start_ms": 100, "end_ms": 300}],
        "sections": [],
        "annotators": [{"id_hash": "sha256:annotator", "version": "guide-v1", "adjudicated": True}],
    }
    errors = validate_annotation(annotation)
    assert "recording.duration_ms must be finite" in errors
    assert "tokens[0].start_ms must be finite" in errors


# ---------------------------------------------------------------------------
# Duplicate record keys: detected and reported, never double-counted
# ---------------------------------------------------------------------------

def test_duplicate_record_keys_reported_not_double_counted() -> None:
    metrics = boundary_metrics(gen_duplicate_rows())
    assert metrics["words"] == 1
    assert metrics["mae_ms"] == 10.0  # first occurrence only, not the mean of both
    assert metrics["duplicates"] == 1
    assert metrics["duplicate_keys"] == [["dup", 0]]


def test_duplicate_line_record_keys_reported_not_double_counted() -> None:
    line = {"track_id": "t1", "line_index": 0, "truth_start_ms": 0, "truth_end_ms": 100, "pred_start_ms": 10, "pred_end_ms": 110}
    metrics = boundary_metrics([line, dict(line, pred_start_ms=210, pred_end_ms=310)], unit="line")
    assert metrics["lines"] == 1
    assert metrics["mae_ms"] == 10.0
    assert metrics["duplicates"] == 1


def test_unicode_keys_flow_through_metrics_and_duplicate_detection() -> None:
    rows = gen_unicode_rows()
    metrics = boundary_metrics(rows)
    assert metrics["words"] == len(rows)
    assert metrics["available"] is True
    duplicated = [rows[0], dict(rows[0])]
    dup_metrics = boundary_metrics(duplicated)
    assert dup_metrics["words"] == 1
    assert dup_metrics["duplicates"] == 1
    assert dup_metrics["duplicate_keys"] == [["歌-0", 0]]


def test_result_schema_detects_duplicate_record_keys() -> None:
    duplicates = gen_duplicate_rows()
    errors = validate_result(gen_result_row(duplicates))
    assert any("duplicate record key: dup/0" in error for error in errors)
    assert validate_result(gen_result_row(gen_valid_word_rows(2))) == []


# ---------------------------------------------------------------------------
# Empty comparisons: explicitly unavailable, never success or zero error
# ---------------------------------------------------------------------------

def test_empty_aggregation_is_unavailable_not_zero_error() -> None:
    empty = boundary_metrics(gen_empty_rows())
    assert empty["available"] is False
    assert empty["reason"] == "no_valid_records"
    assert empty["mae_ms"] is None
    assert empty["median_ms"] is None
    _strict_loads(json.dumps(empty))

    zero = boundary_metrics(gen_valid_word_rows(2))
    assert zero["available"] is True
    assert zero["reason"] is None
    assert zero["mae_ms"] == 0.0  # genuine zero error is distinguishable from None


def test_invalid_only_aggregation_is_unavailable() -> None:
    metrics = boundary_metrics(gen_non_finite_rows() + gen_invalid_span_rows())
    assert metrics["available"] is False
    assert metrics["reason"] == "no_valid_records"
    assert metrics["words"] == 0
    assert metrics["mae_ms"] is None
    assert sum(metrics["rejected"].values()) == 17


def test_compare_cli_empty_comparison_reports_unavailable(tmp_path: Path, capsys) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"predictions": []}), encoding="utf-8")
    b.write_text(json.dumps({"predictions": []}), encoding="utf-8")
    assert compare_main(["--a", str(a), "--b", str(b), "--bootstrap", "100", "--seed", "1"]) != 0
    payload = _strict_loads(capsys.readouterr().out)
    assert payload["status"] == "unavailable"
    assert payload["reason"] == "no_paired_records"
    assert payload["paired_rows"] == 0
    assert payload["estimate"] is None
    assert payload["ci95_low"] is None
    assert payload["ci95_high"] is None


def test_compare_cli_rejects_duplicate_and_invalid_records(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"predictions": gen_valid_word_rows(1)}), encoding="utf-8")

    duplicated = tmp_path / "duplicated.json"
    duplicated.write_text(json.dumps({"predictions": gen_duplicate_rows()}), encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicate record keys"):
        compare_main(["--a", str(duplicated), "--b", str(base)])

    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({"predictions": gen_non_finite_rows()[:1]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="invalid records"):
        compare_main(["--a", str(invalid), "--b", str(base)])


def test_run_cli_strict_json_and_explicit_unavailable_for_empty(tmp_path: Path, capsys) -> None:
    output = tmp_path / "result.json"
    assert run_main(["--tag", "generated", "--output", str(output)]) == 0
    row = _strict_loads(output.read_text(encoding="utf-8"))
    assert row["metrics"]["words"]["available"] is False
    assert row["metrics"]["words"]["reason"] == "no_valid_records"
    assert row["metrics"]["words"]["mae_ms"] is None
    assert row["metrics"]["confidence"]["ece"] is None
    printed = capsys.readouterr().out
    assert "NaN" not in printed and "Infinity" not in printed


# ---------------------------------------------------------------------------
# Confidence: one named event, explicit configurable window
# ---------------------------------------------------------------------------

def test_confidence_is_one_named_event_with_explicit_window() -> None:
    rows = [
        {"track_id": "t1", "word_index": 0, "truth_start_ms": 0, "truth_end_ms": 100,
         "pred_start_ms": 150, "pred_end_ms": 250, "confidence": 1.0},
        {"track_id": "t1", "word_index": 1, "truth_start_ms": 1000, "truth_end_ms": 1100,
         "pred_start_ms": 1250, "pred_end_ms": 1350, "confidence": 1.0},
    ]
    default = confidence_metrics(rows)
    assert default["window_ms"] == 200.0
    assert default["event"] == "start_abs_error_within_200ms"
    assert default["event"] == confidence_event_name(200.0)
    # |start error| <= 200 ms: first row correct, second (250 ms) not.
    assert default["ece"] == pytest.approx(0.5)
    assert default["brier"] == pytest.approx(0.5)

    narrow = confidence_metrics(rows, window_ms=100.0)
    assert narrow["event"] == "start_abs_error_within_100ms"
    assert narrow["window_ms"] == 100.0
    # Under the 100 ms window neither row is correct: the window is explicit,
    # so the two probabilities are never mixed under one unnamed number.
    assert narrow["ece"] == pytest.approx(1.0)
    assert narrow["brier"] == pytest.approx(1.0)


def test_confidence_rejects_invalid_values_instead_of_aggregating() -> None:
    rows = [
        {"track_id": "t1", "word_index": 0, "truth_start_ms": 0, "truth_end_ms": 100,
         "pred_start_ms": 50, "pred_end_ms": 150, "confidence": 0.9},
        {"track_id": "t1", "word_index": 1, "truth_start_ms": 0, "truth_end_ms": 100,
         "pred_start_ms": 10, "pred_end_ms": 110, "confidence": float("nan")},
        {"track_id": "t1", "word_index": 2, "truth_start_ms": 0, "truth_end_ms": 100,
         "pred_start_ms": 10, "pred_end_ms": 110, "confidence": 1.5},
        {"track_id": "t1", "word_index": 3, "truth_start_ms": 0, "truth_end_ms": 100,
         "pred_start_ms": 10, "pred_end_ms": 110, "confidence": "high"},
        {"track_id": "t1", "word_index": 4, "truth_start_ms": float("nan"), "truth_end_ms": 100,
         "pred_start_ms": 10, "pred_end_ms": 110, "confidence": 0.9},
    ]
    metrics = confidence_metrics(rows)
    assert metrics["words"] == 1
    assert metrics["words_received"] == 5
    assert metrics["rejected"]["non_finite_confidence"] == 1
    assert metrics["rejected"]["out_of_range_confidence"] == 1
    assert metrics["rejected"]["non_numeric_confidence"] == 1
    assert metrics["rejected"]["non_finite"] == 1  # NaN timing: excluded, not "incorrect"
    assert metrics["ece"] == pytest.approx(0.1)  # |0.9 - 1| over the single valid row
    assert metrics["available"] is True
    _strict_loads(json.dumps(metrics))


def test_confidence_empty_is_unavailable_not_zero() -> None:
    empty = confidence_metrics(gen_empty_rows())
    assert empty["available"] is False
    assert empty["reason"] == "no_valid_records"
    assert empty["ece"] is None
    assert empty["brier"] is None

    no_confidence = confidence_metrics(gen_valid_word_rows(2))
    assert no_confidence["available"] is False
    assert no_confidence["reason"] == "no_valid_confidence_records"
    assert no_confidence["ece"] is None


def test_run_cli_confidence_window_is_configurable_and_recorded(tmp_path: Path) -> None:
    words = tmp_path / "words.jsonl"
    output = tmp_path / "result.json"
    rows = gen_valid_word_rows(2, error_ms=50.0)
    for row in rows:
        row["confidence"] = 0.8
    _write_jsonl(words, rows)

    assert run_main(["--tag", "generated", "--word-predictions", str(words), "--output", str(output)]) == 0
    row = _strict_loads(output.read_text(encoding="utf-8"))
    assert row["config"]["confidence_window_ms"] == 200.0
    assert row["metrics"]["confidence"]["event"] == "start_abs_error_within_200ms"

    output2 = tmp_path / "result2.json"
    assert run_main(["--tag", "generated", "--word-predictions", str(words), "--output", str(output2),
                     "--confidence-window-ms", "100"]) == 0
    row2 = _strict_loads(output2.read_text(encoding="utf-8"))
    assert row2["config"]["confidence_window_ms"] == 100.0
    assert row2["metrics"]["confidence"]["event"] == "start_abs_error_within_100ms"
    assert row2["metrics"]["confidence"]["window_ms"] == 100.0


# ---------------------------------------------------------------------------
# Degenerate spans and bootstrap guards
# ---------------------------------------------------------------------------

def test_degenerate_zero_length_spans_are_valid_and_bounded() -> None:
    metrics = boundary_metrics(gen_degenerate_rows())
    assert metrics["available"] is True
    assert metrics["words"] == 3
    assert 0.0 <= metrics["mean_boundary_iou"] <= 1.0
    for name in ("mae_ms", "median_ms", "p95_ms", "duration_mae_ms"):
        assert math.isfinite(metrics[name])


def test_keyless_rows_remain_aggregatable_for_backward_compatibility() -> None:
    rows = [{"truth_start_ms": 0, "pred_start_ms": 10, "truth_end_ms": 100, "pred_end_ms": 120}]
    metrics = boundary_metrics(rows)
    assert metrics["available"] is True
    assert metrics["words"] == 1
    assert metrics["unkeyed"] == 1
    assert metrics["mae_ms"] == 10.0


def test_paired_bootstrap_rejects_empty_non_finite_and_zero_samples() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([], [])
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0], samples=0)
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap([float("nan")], [1.0])
    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap([1.0], [float("inf")])
    valid = gen_valid_word_rows(2, error_ms=10.0)
    worse = gen_valid_word_rows(2, track_id="t2", error_ms=30.0)
    with pytest.raises(ValueError, match="must be valid"):
        paired_bootstrap_metric(valid, gen_non_finite_rows()[:2])
    result = paired_bootstrap_metric(valid, worse, samples=100, seed=1)
    assert result["estimate"] == pytest.approx(-20.0)
    assert result["metric"] == "start_abs_error_ms"


def test_prepare_rows_report_shape_is_explicit() -> None:
    rows = gen_valid_word_rows(2) + gen_duplicate_rows() + gen_non_finite_rows()[:1]
    valid, report = prepare_rows(rows)
    assert len(valid) == 3  # two generated + first occurrence of the duplicate pair
    assert report["received"] == len(rows)
    assert report["used"] == 3
    assert report["duplicates"] == 1
    assert report["rejected"]["non_finite"] == 1
    assert set(report["rejected"]) == {
        "not_an_object", "missing_field", "non_numeric", "non_finite",
        "negative_timestamp", "end_before_start", "out_of_range",
    }
