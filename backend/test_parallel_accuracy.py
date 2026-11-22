from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))


def test_provider_line_timestamps_map_only_matching_contiguous_spans():
    from ttml_fixer.services.aligner import build_soft_line_anchors
    from ttml_fixer.services.lyrics_providers.base import LineTiming

    anchors = build_soft_line_anchors(
        "we are together hold on bridge ends".split(),
        [
            LineTiming("we are together", 1000, 2200),
            LineTiming("hold on", 2400, 3000),
            LineTiming("not present", 4000, 5000),
        ],
    )

    assert [(row["index"], row.get("start_ms"), row.get("end_ms")) for row in anchors] == [
        (0, 1000, None),
        (2, None, 2200),
        (3, 2400, None),
        (4, None, 3000),
    ]


def test_provider_line_miss_does_not_reassociate_a_later_repeated_line():
    from ttml_fixer.services.aligner import build_soft_line_anchors
    from ttml_fixer.services.lyrics_providers.base import LineTiming

    anchors = build_soft_line_anchors(
        "we are young we are young".split(),
        [
            LineTiming("we are yong", 1000, 1800),
            LineTiming("we are young", 3000, 3800),
        ],
    )

    assert anchors == []


def test_provider_line_anchor_is_weak_and_bounded():
    from ttml_fixer.services.aligner import global_constrained_optimize

    result = global_constrained_optimize(
        [[{"word": "hold", "start_ms": 1000, "end_ms": 1500, "confidence": 0.65}]],
        5000,
        anchors=[
            {
                "index": 0,
                "start_ms": 0,
                "end_ms": 5000,
                "confidence": 0.6,
                "weight": 0.35,
                "max_shift_ms": 250,
                "hard": False,
                "source": "provider_line_start",
            }
        ],
    )

    row = result[0]
    assert 900 <= row["start_ms"] <= 1000
    assert 1500 <= row["end_ms"] <= 1600
    assert "bounded_soft_anchor" in row["provenance"]["constraints"]


def test_align_batch_partitions_by_count_without_model_calls(monkeypatch):
    import ttml_fixer.services.aligner as aligner_module

    monkeypatch.setenv("TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS", "2")
    monkeypatch.setenv("TTML_FIXER_ALIGN_BATCH_MAX_SECONDS", "999")
    calls: list[int] = []
    instance = aligner_module.Aligner()

    def fake_chunk(segments, sample_rate, language):
        calls.append(len(segments))
        return [[{"word": text, "start_ms": 0, "end_ms": 60}] for _, text in segments]

    monkeypatch.setattr(instance, "_align_batch_chunk", fake_chunk)
    segments = [(torch.zeros(1600), f"word-{i}") for i in range(5)]

    result = instance.align_batch(segments)

    assert len(result) == 5
    assert calls == [2, 2, 1]
