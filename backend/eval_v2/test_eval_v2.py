from __future__ import annotations

import json
from pathlib import Path

from eval_v2.compare import main as compare_main
from eval_v2.metrics import boundary_metrics, raw_boundary_rows, slice_metrics
from eval_v2.run import main as run_main
from eval_v2.schema import validate_manifest, validate_result


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_manifest_validation_requires_reproducibility_fields() -> None:
    errors = validate_manifest({"version": "dev", "tracks": [{"id": "t1", "split": "dev"}, {"id": "t1", "split": "test"}]})
    assert "duplicate track id: t1" in errors
    assert "tracks[0] missing reproducibility field: audio_hash" in errors
    assert "tracks[0] missing reproducibility field: license" in errors


def test_raw_word_and_line_metrics_include_tails_and_iou() -> None:
    rows = [
        {"track_id": "t1", "word_index": 0, "truth_start_ms": 0, "pred_start_ms": 10, "truth_end_ms": 100, "pred_end_ms": 120},
        {"track_id": "t1", "word_index": 1, "truth_start_ms": 1000, "pred_start_ms": 1300, "truth_end_ms": 1200, "pred_end_ms": 1400},
    ]
    metrics = boundary_metrics(rows)
    raw = raw_boundary_rows(rows)
    assert metrics["words"] == 2
    assert metrics["end_mae_ms"] == 110
    assert metrics["end_p95_ms"] > 0
    assert 0 < metrics["mean_boundary_iou"] < 1
    assert raw[0]["start_error_ms"] == 10
    assert raw[1]["duration_abs_error_ms"] == 100


def test_slice_metrics_group_by_requested_metadata() -> None:
    rows = [
        {"track_id": "t1", "word_index": 0, "genre": "rock", "language": "en", "truth_start_ms": 0, "pred_start_ms": 10, "truth_end_ms": 100, "pred_end_ms": 100},
        # R1.4: the pred span must be ordered (end >= start); the evaluator now
        # rejects/classifies reversed spans instead of silently aggregating them.
        {"track_id": "t2", "word_index": 0, "genre": "pop", "language": "es", "truth_start_ms": 0, "pred_start_ms": 200, "truth_end_ms": 100, "pred_end_ms": 210},
    ]
    slices = slice_metrics(rows, ["genre", "language"])
    assert slices["genre"]["rock"]["mae_ms"] == 10
    assert slices["language"]["es"]["mae_ms"] == 200


def test_run_cli_packages_words_lines_and_slices(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": "dev", "tracks": [{"id": "t1", "split": "dev", "audio_hash": "sha256:abc", "license": "fixture"}]}), encoding="utf-8")
    words = tmp_path / "words.jsonl"
    lines = tmp_path / "lines.jsonl"
    output = tmp_path / "result.json"
    _write_jsonl(words, [{"track_id": "t1", "word_index": 0, "genre": "rock", "truth_start_ms": 0, "pred_start_ms": 20, "truth_end_ms": 100, "pred_end_ms": 130, "confidence": 0.9}])
    _write_jsonl(lines, [{"track_id": "t1", "line_index": 0, "genre": "rock", "truth_start_ms": 0, "pred_start_ms": 40, "truth_end_ms": 1000, "pred_end_ms": 1100}])

    assert run_main(["--manifest", str(manifest), "--tag", "unit", "--word-predictions", str(words), "--line-predictions", str(lines), "--slice", "genre", "--output", str(output)]) == 0
    row = json.loads(output.read_text(encoding="utf-8"))
    assert not validate_result(row)
    assert row["metrics"]["words"]["mae_ms"] == 20
    assert row["metrics"]["lines"]["mae_ms"] == 40
    assert row["metrics"]["raw_words"][0]["end_abs_error_ms"] == 30
    assert row["metrics"]["slices"]["genre"]["rock"]["words"] == 1


def test_compare_cli_pairs_by_track_and_word_key(tmp_path: Path, capsys) -> None:
    def result(path: Path, start_error: int) -> None:
        path.write_text(json.dumps({"predictions": [{"track_id": "t1", "word_index": 0, "truth_start_ms": 0, "pred_start_ms": start_error, "truth_end_ms": 100, "pred_end_ms": 100}]}), encoding="utf-8")

    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    result(a, 10)
    result(b, 30)
    assert compare_main(["--a", str(a), "--b", str(b), "--bootstrap", "100", "--seed", "1"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["paired_rows"] == 1
    assert payload["estimate"] == -20
