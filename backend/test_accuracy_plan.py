from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))


def test_global_projection_distributes_overlap_without_suffix_shift():
    from ttml_fixer.services.aligner import project_timings

    projected = project_timings(
        [
            {"word": "a", "start_ms": 0, "end_ms": 1000},
            {"word": "b", "start_ms": 500, "end_ms": 700},
            {"word": "c", "start_ms": 800, "end_ms": 900},
        ],
        2000,
    )
    assert [row["word"] for row in projected] == ["a", "b", "c"]
    assert all(row["start_ms"] <= row["end_ms"] for row in projected)
    assert all(
        left["end_ms"] <= right["start_ms"]
        for left, right in zip(projected, projected[1:], strict=False)
    )
    assert projected[-1]["start_ms"] < 1000
    assert projected[0]["was_clamped"] and projected[1]["was_clamped"]


def test_shorthand_lattice_preserves_display_and_adds_paths():
    from ttml_fixer.services.lyric_lattice import (
        build_lattice,
        canonical_alignment_words,
        mark_states,
    )

    tokens = build_lattice("IDK tbh i.d.k.")
    assert [token.display for token in tokens] == ["IDK", "tbh", "i.d.k."]
    assert {path.text for path in tokens[0].paths} >= {"IDK", "eye dee kay", "i don't know"}
    marked = mark_states(tokens, unsung={1})
    assert marked[1].state == "unsung"
    assert marked[0].state == "sung"
    assert canonical_alignment_words(tokens)[:3] == ["IDK", "tbh", "i.d.k."]


def test_projection_preserves_global_timing_invariants_under_chain_overlap():
    from ttml_fixer.constants import MIN_WORD_MS
    from ttml_fixer.services.aligner import project_timings

    projected = project_timings(
        [
            {"word": "a", "start_ms": 100, "end_ms": 800},
            {"word": "b", "start_ms": 200, "end_ms": 300},
            {"word": "c", "start_ms": 250, "end_ms": 1200},
            {"word": "d", "start_ms": -100, "end_ms": 5000},
        ],
        2000,
    )
    assert projected[0]["start_ms"] >= 0
    assert projected[-1]["end_ms"] <= 2000
    assert all(row["end_ms"] - row["start_ms"] >= MIN_WORD_MS for row in projected)
    assert all(
        left["end_ms"] <= right["start_ms"]
        for left, right in zip(projected, projected[1:], strict=False)
    )
    assert any(row["was_clamped"] for row in projected)


def test_reconciliation_retains_unsung_and_uncertain_provenance():
    from ttml_fixer.services.lyric_check import reconcile, redistribute

    words: list[str] = ["hello", "small", "mismatch", "outro", "words", "never", "sung", "here"]
    rec = reconcile(
        words,
        "hello tiny mismatch",
    )
    assert rec.provenance[0] == "exact_transcript_match"
    assert rec.provenance[1] == "short_uncertain_run"
    assert rec.unsung_runs == [(3, 8)]
    out = redistribute(
        [
            {"word": "hello", "start_ms": 0, "end_ms": 200},
            {"word": "small", "start_ms": 200, "end_ms": 400},
            {"word": "mismatch", "start_ms": 400, "end_ms": 600},
        ],
        rec,
    )
    assert out[1]["token_state"] == "uncertain"
    assert out[-1]["unsung"] is True
    assert out[-1]["provenance"] == "unsung_run"


def test_provider_ranker_penalizes_duration_conflict():
    from ttml_fixer.services.lyrics_providers import LyricsCandidate, rank_candidates

    good = LyricsCandidate(
        provider="local",
        track_name="Song",
        artists=["Artist"],
        duration_ms=180000,
        plain_lyrics="hello",
    )
    wrong = LyricsCandidate(
        provider="local",
        track_name="Song (Live)",
        artists=["Artist"],
        duration_ms=240000,
        plain_lyrics="hello",
    )
    ranked = rank_candidates([wrong, good], title="Song", artists=["Artist"], duration_ms=180000)
    assert ranked[0].candidate is good
    assert "duration_conflict" in ranked[1].reasons


def test_eval_v2_metrics_include_word_end_and_tail_metrics():
    from eval_v2.metrics import boundary_metrics, paired_bootstrap

    rows = [
        {"truth_start_ms": 0, "pred_start_ms": 10, "truth_end_ms": 100, "pred_end_ms": 120},
        {"truth_start_ms": 1000, "pred_start_ms": 1300, "truth_end_ms": 1200, "pred_end_ms": 1400},
    ]
    metrics = boundary_metrics(rows)
    assert metrics["end_mae_ms"] == 110
    assert metrics["p95_ms"] > 0
    result = paired_bootstrap([10, 20], [20, 40], samples=100, seed=1)
    assert result["samples"] == 100
    assert result["estimate"] < 0


def test_track_context_accepts_plugin_aliases():
    from ttml_fixer.models import TrackContext

    context = TrackContext.model_validate(
        {
            "spotifyId": "abc",
            "durationMs": 1234,
            "sourceLines": [{"text": "hello", "index": 0}],
            "clientPlaybackOffsetMs": 42,
        }
    )
    assert context.spotify_id == "abc"
    assert context.duration_ms == 1234
    assert context.source_lines[0]["text"] == "hello"
    assert context.client_playback_offset_ms == 42


def test_confidence_summary_does_not_invent_scores_for_unscored_words():
    from ttml_fixer.services.pipeline import _confidence_summary

    summary = _confidence_summary(
        [
            {"confidence": 0.8, "uncertainty_ms": 30, "source_experts": ["aligner"]},
            {"token_state": "unsung", "uncertainty_ms": 200},
        ],
        ["alignment"],
    )
    assert summary["confidence"] == 0.8
    assert summary["uncertainty_ms"] == 115
    assert summary["scored_words"] == 1
    assert summary["degraded"] == ["alignment"]
