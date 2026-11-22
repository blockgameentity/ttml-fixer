from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "src"))


def test_vocal_activity_segments_long_gaps_and_provenance():
    from ttml_fixer.services.aligner import segment_vocal_activity

    sr = 1000
    audio = np.concatenate(
        [
            np.ones(1000, dtype=np.float32),
            np.zeros(300, dtype=np.float32),
            np.ones(1000, dtype=np.float32),
        ]
    )
    regions = segment_vocal_activity(audio, sr, frame_ms=10, min_silence_ms=100)
    assert len(regions) == 2
    assert regions[0]["end_ms"] <= 1010
    assert regions[1]["start_ms"] >= 1290
    assert regions[0]["source_experts"] == ["vocal_energy_vad"]
    assert regions[0]["provenance"]["extractor"] == "energy_hysteresis_v1"


def test_vocal_separation_failure_never_returns_the_full_mix(monkeypatch):
    import torch

    from ttml_fixer.services import aligner as aligner_module
    from ttml_fixer.services import separator as separator_module

    class FailingSeparator:
        def separate(self, waveform, sample_rate):
            raise RuntimeError("separator failed")

        def unload(self):
            pass

    monkeypatch.setattr(separator_module, "enabled", lambda: True)
    monkeypatch.setattr(separator_module, "get_separator", lambda: FailingSeparator())
    monkeypatch.setattr(aligner_module, "keep_models_loaded", lambda: False)

    waveform = torch.zeros(16000, dtype=torch.float32)
    with pytest.raises(
        aligner_module.VocalSeparationError,
        match="refusing to align the full mix",
    ):
        aligner_module.Aligner._isolate_vocals(waveform, 16000)


def test_identical_cloned_mix_is_not_accepted_as_a_vocal_stem(monkeypatch):
    import torch

    from ttml_fixer.services import aligner as aligner_module
    from ttml_fixer.services import separator as separator_module

    class CloneSeparator:
        def separate(self, waveform, sample_rate):
            return waveform.clone()

        def unload(self):
            pass

    monkeypatch.setattr(separator_module, "enabled", lambda: True)
    monkeypatch.setattr(separator_module, "get_separator", lambda: CloneSeparator())
    monkeypatch.setattr(aligner_module, "keep_models_loaded", lambda: False)

    waveform = torch.linspace(-1, 1, 16000)
    with pytest.raises(
        aligner_module.VocalSeparationError,
        match="original full mix",
    ):
        aligner_module.Aligner._isolate_vocals(waveform, 16000)


def test_mock_alignment_still_requires_a_non_mix_vocal_stem(monkeypatch):
    import torch

    from ttml_fixer.services import aligner as aligner_module
    from ttml_fixer.services import separator as separator_module

    class CloneSeparator:
        def separate(self, waveform, sample_rate):
            return waveform.clone()

        def unload(self):
            pass

    monkeypatch.setattr(aligner_module, "MOCK_MODE", True)
    monkeypatch.setattr(separator_module, "enabled", lambda: True)
    monkeypatch.setattr(separator_module, "get_separator", lambda: CloneSeparator())

    with pytest.raises(
        aligner_module.VocalSeparationError,
        match="original full mix",
    ):
        aligner_module.Aligner(device="cpu").align(
            torch.zeros(16000),
            "hello world",
            16000,
        )


def test_batched_refinements_consume_the_separated_vocal_audio(monkeypatch):
    import torch

    from ttml_fixer.services import aligner as aligner_module
    from ttml_fixer.services import separator as separator_module

    class FakeSeparator:
        def separate(self, waveform, sample_rate):
            return torch.ones_like(waveform)

        def unload(self):
            pass

    class FakeModel:
        def align(self, **kwargs):
            return [
                SimpleNamespace(items=[SimpleNamespace(text="hello", start_time=0.0, end_time=0.4)])
            ]

    seen_audio = []

    def capture_boundary_refinement(timings, audio, sample_rate):
        seen_audio.append(audio.copy())
        return timings

    monkeypatch.setattr(aligner_module, "MOCK_MODE", False)
    monkeypatch.setattr(aligner_module, "boundary_refinement_enabled", lambda: True)
    monkeypatch.setattr(aligner_module, "beat_refinement_enabled", lambda: False)
    monkeypatch.setattr(
        aligner_module.Aligner,
        "_refine_boundaries_10ms",
        staticmethod(capture_boundary_refinement),
    )
    monkeypatch.setattr(separator_module, "enabled", lambda: True)
    monkeypatch.setattr(separator_module, "get_separator", lambda: FakeSeparator())

    aligner = aligner_module.Aligner(device="cpu")
    # The fake stands in for the loaded checkpoint; monkeypatch keeps the
    # assignment out of the type contract the real aligner enforces.
    monkeypatch.setattr(aligner, "model", FakeModel())
    aligner._loaded = True
    mix = torch.zeros(16000)

    result = aligner._align_batch_chunk([(mix, "hello")], 16000)

    assert result[0][0]["word"] == "hello"
    assert len(seen_audio) == 1
    assert np.all(seen_audio[0] == 1.0)


def test_disabled_vocal_separation_is_an_alignment_error(monkeypatch):
    import torch

    from ttml_fixer.services import aligner as aligner_module
    from ttml_fixer.services import separator as separator_module

    monkeypatch.setattr(separator_module, "enabled", lambda: False)

    with pytest.raises(
        aligner_module.VocalSeparationError,
        match="separation is required",
    ):
        aligner_module.Aligner._isolate_vocals(torch.zeros(16000), 16000)


def test_sentence_pipeline_does_not_replace_vocal_failure_with_even_timings(
    monkeypatch,
):
    import torch

    from ttml_fixer.services import aligner as aligner_module
    from ttml_fixer.services import pipeline

    class FailingAligner:
        def align_batch(self, segments, sample_rate=16000):
            raise aligner_module.VocalSeparationError("separation failed")

    monkeypatch.setattr(aligner_module, "get_aligner", lambda: FailingAligner())

    with pytest.raises(RuntimeError, match="refusing to use full-mix timings"):
        pipeline._align_sentence_segments(
            torch.zeros(16000),
            [{"text": "hello world", "start_ms": 0, "end_ms": 1000}],
            16000,
        )


def test_anchor_extraction_and_chain_reject_wrong_order():
    from ttml_fixer.services.aligner import extract_alignment_anchors, select_anchor_chain

    words = "we carry starlight through the midnight garden again".split()
    timings = [
        {"word": word, "start_ms": i * 400, "end_ms": i * 400 + 250, "confidence": 0.9}
        for i, word in enumerate(words)
    ]
    anchors = extract_alignment_anchors(words, timings)
    assert any(anchor["word"] == "starlight" for anchor in anchors)
    assert all(anchor["source_experts"] for anchor in anchors)
    # The candidate chain must never follow a timestamp backwards.
    reversed_candidate = dict(next(anchor for anchor in anchors if anchor["word"] == "garden"))
    reversed_candidate["start_ms"] = 100
    chain = select_anchor_chain(anchors + [reversed_candidate], len(words), 4000)
    assert [anchor["index"] for anchor in chain] == sorted(anchor["index"] for anchor in chain)
    assert [anchor["start_ms"] for anchor in chain] == sorted(
        anchor["start_ms"] for anchor in chain
    )
    assert all(anchor["chain_selected"] for anchor in chain)


def test_repetition_structure_exposes_chorus_occurrences_and_graph():
    from ttml_fixer.services.aligner import detect_repeated_sections

    words = "verse starts here we are together hold on we are together hold on bridge ends".split()
    timings = [
        {"word": word, "start_ms": i * 100, "end_ms": i * 100 + 80} for i, word in enumerate(words)
    ]
    structure = detect_repeated_sections(words, timings, min_words=3)
    assert structure["repeated_groups"]
    group = max(structure["repeated_groups"], key=lambda item: len(item["phrase"]))
    assert len(group["occurrences"]) >= 2
    assert any(section["label"] == "chorus" for section in structure["sections"])
    assert structure["graph"]["nodes"]


def test_multi_view_instrumentation_reports_views_without_model_calls():
    from ttml_fixer.services.aligner import build_audio_views, instrument_audio_views

    mix = np.linspace(-1, 1, 1000, dtype=np.float32)
    vocals = np.sin(np.linspace(0, 20, 1000)).astype(np.float32)
    views = build_audio_views(mix, vocals, 1000)
    diagnostics = instrument_audio_views(views)
    assert {view["name"] for view in diagnostics} == {
        "original_mix",
        "vocal_stem",
        "vocal_plus_mix",
    }
    assert all("vocal_occupancy" in view for view in diagnostics)
    assert all(
        view["provenance"]["instrumentation"] == "multi_view_audio_v1" for view in diagnostics
    )


def test_global_optimizer_is_monotonic_and_retains_provenance():
    from ttml_fixer.services.aligner import global_constrained_optimize

    primary = [
        {"word": "one", "start_ms": 0, "end_ms": 500, "source_experts": ["qwen"]},
        {"word": "two", "start_ms": 300, "end_ms": 700, "source_experts": ["qwen"]},
        {"word": "three", "start_ms": 650, "end_ms": 900, "source_experts": ["qwen"]},
    ]
    ctc = [
        {"word": "one", "start_ms": 40, "end_ms": 450, "score": 0.9, "source_experts": ["ctc"]},
        {"word": "two", "start_ms": 480, "end_ms": 720, "score": 0.8, "source_experts": ["ctc"]},
        {"word": "three", "start_ms": 730, "end_ms": 980, "score": 0.7, "source_experts": ["ctc"]},
    ]
    result = global_constrained_optimize(
        [primary, ctc],
        1000,
        anchors=[{"index": 1, "start_ms": 500, "end_ms": 700, "confidence": 1.0, "hard": True}],
        view_diagnostics=[{"name": "vocal_stem"}],
    )
    assert [row["word"] for row in result] == ["one", "two", "three"]
    assert all(
        left["end_ms"] <= right["start_ms"] for left, right in zip(result, result[1:], strict=False)
    )
    assert result[1]["provenance"]["anchor_id"] == "anchor_1"
    assert result[1]["provenance"]["optimizer"] == "global_monotonic_projection_v1"
    assert result[0]["source_experts"] == ["ctc", "qwen"]
    assert result[0]["provenance"]["audio_views"] == ["vocal_stem"]
    assert all("uncertainty_ms" in row for row in result)
