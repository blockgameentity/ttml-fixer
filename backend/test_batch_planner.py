from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ttml_fixer.services.batch_planner import (  # noqa: E402
    BatchItem,
    BatchItemRejected,
    BatchLimits,
    BatchRejectionReason,
    is_resource_failure,
    plan_batches,
    split_for_retry,
)


def test_planner_enforces_duration_padded_size_tokens_and_stable_indices():
    limits = BatchLimits(
        max_items=3,
        max_item_seconds=10,
        max_total_seconds=12,
        max_padded_samples=20,
        max_tokens=4,
    )
    plans = plan_batches(
        [
            BatchItem(11, 8, 1),
            BatchItem(12, 4, 1),
            BatchItem(13, 5, 2),
            BatchItem(14, 1, 2),
        ],
        sample_rate=1,
        limits=limits,
    )

    assert [plan.indices for plan in plans] == [(11, 12), (13, 14)]
    assert plans[0].total_samples == 12
    assert plans[0].padded_samples == 16  # 2 items × the 8-sample longest item
    assert plans[0].total_tokens == 2
    assert plans[1].padded_samples == 10
    assert all(plan.padded_samples <= limits.max_padded_samples for plan in plans)


def test_planner_splits_on_summed_duration_and_rejects_unsplittable_items():
    limits = BatchLimits(4, 10, 12, 40, 5)
    plans = plan_batches(
        [BatchItem(0, 8, 1), BatchItem(1, 5, 1)],
        sample_rate=1,
        limits=limits,
    )
    assert [plan.indices for plan in plans] == [(0,), (1,)]

    with pytest.raises(BatchItemRejected) as duration_error:
        plan_batches([BatchItem(9, 11, 1)], sample_rate=1, limits=limits)
    assert duration_error.value.index == 9
    assert duration_error.value.reason is BatchRejectionReason.ITEM_DURATION
    assert duration_error.value.requires_split is True

    with pytest.raises(BatchItemRejected) as token_error:
        plan_batches([BatchItem(4, 1, 6)], sample_rate=1, limits=limits)
    assert token_error.value.reason is BatchRejectionReason.TOKENS

    padded_limited = BatchLimits(4, 10, 10, 3, 5)
    with pytest.raises(BatchItemRejected) as padded_error:
        plan_batches([BatchItem(6, 4, 1)], sample_rate=1, limits=padded_limited)
    assert padded_error.value.reason is BatchRejectionReason.PADDED_SIZE

    total_limited = BatchLimits(4, 10, 5, 20, 5)
    with pytest.raises(BatchItemRejected) as total_error:
        plan_batches([BatchItem(5, 6, 1)], sample_rate=1, limits=total_limited)
    assert total_error.value.reason is BatchRejectionReason.TOTAL_DURATION


def test_resource_classification_and_retry_split_are_finite_and_ordered():
    assert is_resource_failure(MemoryError("allocation failed"))
    assert is_resource_failure(RuntimeError("CUDA out of memory"))
    assert is_resource_failure(RuntimeError("CUDA error: out of memory"))
    assert not is_resource_failure(RuntimeError("invalid transcript"))
    assert split_for_retry((BatchItem(0, 1), BatchItem(1, 1), BatchItem(2, 1))) == (
        (BatchItem(0, 1),),
        (BatchItem(1, 1), BatchItem(2, 1)),
    )


def _align_result(text: str):
    return SimpleNamespace(
        items=[
            SimpleNamespace(text=word, start_time=0.1 + 0.2 * i, end_time=0.2 + 0.2 * i)
            for i, word in enumerate(text.split())
        ]
    )


def test_align_batch_model_adapter_never_exceeds_planned_call_ceiling(monkeypatch):
    import ttml_fixer.services.aligner as aligner_module

    monkeypatch.setenv("TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS", "2")
    monkeypatch.setenv("TTML_FIXER_ALIGN_BATCH_MAX_SECONDS", "10")
    monkeypatch.setattr(aligner_module, "MOCK_MODE", False)
    instance = aligner_module.Aligner(device="cpu")
    instance._loaded = True
    cast(Any, instance)._isolate_vocals = lambda waveform, sample_rate: waveform

    class ControlledAligner:
        def __init__(self):
            self.calls: list[tuple[int, int]] = []

        def align(self, *, audio, text, language):
            del language
            self.calls.append((len(audio), max(len(values) for values, _sr in audio)))
            assert len(audio) <= 2
            assert len(text) == len(audio)
            return [_align_result(value) for value in text]

    adapter = ControlledAligner()
    cast(Any, instance).model = adapter
    segments = [
        (torch.zeros(10 * 16000), "one"),
        (torch.zeros(2 * 16000), "two"),
        (torch.zeros(3 * 16000), "three"),
    ]

    results = instance.align_batch(segments, sample_rate=16000)

    assert [len(rows) for rows in results] == [1, 1, 1]
    assert [call[0] for call in adapter.calls] == [1, 2]
    assert [call[1] for call in adapter.calls] == [10 * 16000, 3 * 16000]


def test_align_model_adapter_retries_only_resource_failures(monkeypatch):
    import ttml_fixer.services.aligner as aligner_module

    instance = aligner_module.Aligner(device="cpu")
    instance._loaded = True

    class OOMAdapter:
        def __init__(self):
            self.calls = []

        def align(self, *, audio, text, language):
            del language
            self.calls.append(len(audio))
            if len(audio) > 1:
                raise RuntimeError("CUDA out of memory")
            return [_align_result(value) for value in text]

    adapter = OOMAdapter()
    cast(Any, instance).model = adapter
    output = instance._align_model_batch(
        [((np.zeros(4, dtype=np.float32)), 16000) for _ in range(3)],
        ["a", "b", "c"],
        "English",
    )
    assert len(output) == 3
    assert adapter.calls == [3, 1, 2, 1, 1]

    class BrokenAdapter:
        def __init__(self):
            self.calls = 0

        def align(self, **_kwargs):
            self.calls += 1
            raise ValueError("bad input")

    broken = BrokenAdapter()
    cast(Any, instance).model = broken
    with pytest.raises(ValueError, match="bad input"):
        instance._align_model_batch(
            [((np.zeros(4, dtype=np.float32)), 16000) for _ in range(2)],
            ["a", "b"],
            "English",
        )
    assert broken.calls == 1


@dataclass
class VirtualSlice:
    size: int

    @property
    def shape(self):
        return (self.size,)

    def __len__(self):
        return self.size

    def astype(self, _dtype):
        return self


class VirtualTimeline:
    """A generated timeline with real sample metadata and no backing PCM."""

    def __init__(self, samples: int):
        self.shape = (samples,)

    def __getitem__(self, selection):
        start, stop, step = selection.indices(self.shape[0])
        assert step == 1
        return VirtualSlice(max(0, stop - start))


def test_long_alignment_uses_bounded_anchor_windows_and_offsets_once(monkeypatch):
    import ttml_fixer.services.aligner as aligner_module

    monkeypatch.setenv("TTML_FIXER_ALIGN_BATCH_MAX_SEGMENTS", "2")
    instance = aligner_module.Aligner(device="cpu")
    words = ["same", "same", "blue", "blue", "go", "go", "home", "home", "again", "again"]
    lines = [
        {"text": "same same", "start_ms": 0, "end_ms": 70000},
        {"text": "blue blue", "start_ms": 70000, "end_ms": 140000},
        {"text": "go go", "start_ms": 140000, "end_ms": 210000},
        {"text": "home home", "start_ms": 210000, "end_ms": 280000},
        {"text": "again again", "start_ms": 280000, "end_ms": 350000},
    ]
    calls = []

    def fake_batch(audios, texts, language):
        del language
        lengths = [len(samples) for samples, _sample_rate in audios]
        calls.append((len(audios), lengths))
        assert max(lengths) < 300 * 16000
        assert all(len(text.split()) == 2 for text in texts)
        return [_align_result(text) for text in texts]

    cast(Any, instance)._align_model_batch = fake_batch
    audio = VirtualTimeline(350 * 16000)
    timings = instance._align_in_chunks(
        cast(np.ndarray, audio),
        words,
        sample_rate=16000,
        total_ms=350000,
        language="English",
        soft_line_timings=lines,
    )

    assert [batch_size for batch_size, _lengths in calls] == [2, 2, 1]
    assert len(timings) == len(words)
    assert [row["word"] for row in timings] == words
    assert timings[2]["start_ms"] == 69800  # 100ms local + 69,700ms window offset
    assert timings[3]["start_ms"] == 70000
    assert sum(len(group[1]) for group in calls) == len(lines)


def test_long_alignment_rejects_ambiguous_mapping_without_full_clip_call():
    from ttml_fixer.services.aligner import Aligner, LongAudioMappingError

    instance = Aligner(device="cpu")
    calls = []
    cast(Any, instance)._align_model_batch = (
        lambda audios, texts, language: calls.append((audios, texts, language)) or []
    )
    with pytest.raises(LongAudioMappingError, match="requires contiguous"):
        instance._align_in_chunks(
            cast(np.ndarray, VirtualTimeline(301 * 16000)),
            ["we", "repeat"],
            sample_rate=16000,
            total_ms=301000,
            language="English",
        )
    assert calls == []


def test_oversized_refinement_windows_split_at_word_indices(monkeypatch):
    import ttml_fixer.services.aligner as aligner_module

    monkeypatch.setattr(aligner_module, "align_batch_max_seconds", lambda: 1.8)
    instance = aligner_module.Aligner(device="cpu")
    words = ["alpha", "beta", "gamma", "delta"]
    timings = [
        {"word": word, "start_ms": index * 1000, "end_ms": index * 1000 + 250}
        for index, word in enumerate(words)
    ]
    calls = []

    def fake_batch(audios, texts, language):
        del language
        calls.append((len(audios), texts))
        return [_align_result(text) for text in texts]

    cast(Any, instance)._align_model_batch = fake_batch
    refined = instance._refine_in_windows(
        np.zeros(4 * 16000, dtype=np.float32), words, timings, 16000, "English"
    )

    assert [size for size, _texts in calls] == [1, 2]
    assert [text for _size, texts in calls for text in texts] == [
        "alpha beta",
        "gamma",
        "delta",
    ]
    assert [row["word"] for row in refined] == words


def test_refinement_windows_are_batched_and_offsets_are_applied_once():
    from ttml_fixer.services.aligner import Aligner

    instance = Aligner(device="cpu")
    words = [f"word{i}" for i in range(10)]
    timings = [
        {"word": word, "start_ms": index * 200, "end_ms": index * 200 + 150}
        for index, word in enumerate(words)
    ]
    audio = np.zeros(5 * 16000, dtype=np.float32)
    seen = []

    def fake_batch(audios, texts, language):
        del language
        seen.append((len(audios), [len(samples) for samples, _sr in audios]))
        return [_align_result(text) for text in texts]

    cast(Any, instance)._align_model_batch = fake_batch
    refined = instance._refine_in_windows(audio, words, timings, 16000, "English")

    assert seen and max(size for size, _lengths in seen) <= 8
    assert len(refined) == len(words)
    # Window starting at lyric index 8 has a 1.3s crop offset; model's 100ms
    # local start is translated to 1.4s exactly once.
    assert refined[8]["start_ms"] == 1400
    assert refined[9]["word"] == "word9"


def test_transcriber_chunks_over_300_seconds_without_whole_clip_call(monkeypatch):
    import ttml_fixer.services.transcriber as transcriber_module

    monkeypatch.setattr(transcriber_module, "MOCK_MODE", False)
    instance = transcriber_module.Transcriber(device="cpu")
    instance.max_batch_items = 1
    instance._loaded = True
    cast(Any, instance)._silence_split_points = lambda audio, sample_rate, target_seconds: []

    class ControlledASR:
        def __init__(self):
            self.calls = []
            self.next_part = 0

        def transcribe(self, *, audio, language):
            del language
            self.calls.append([len(samples) for samples, _sample_rate in audio])
            assert all(len(samples) <= 90 for samples, _sample_rate in audio)
            result = [
                SimpleNamespace(text=f"part{self.next_part + i}", language="English")
                for i in range(len(audio))
            ]
            self.next_part += len(audio)
            return result

    adapter = ControlledASR()
    cast(Any, instance).model = adapter
    result = instance.transcribe_result(torch.zeros(301), sample_rate=1)

    assert result.text == "part0 part1 part2 part3"  # one-item batches preserve chunk order
    assert adapter.calls == [[90], [90], [90], [31]]


def test_transcriber_retries_resource_errors_only_and_preserves_chunk_indices():
    from ttml_fixer.services.transcriber import Transcriber

    instance = Transcriber(device="cpu")
    instance.max_batch_items = 3

    class OOMASR:
        def __init__(self):
            self.calls = []

        def transcribe(self, *, audio, language):
            del language
            self.calls.append(len(audio))
            if len(audio) > 1:
                raise RuntimeError("CUDA out of memory")
            index = int(audio[0][0][0])
            return [SimpleNamespace(text=f"chunk{index}", language="English")]

    adapter = OOMASR()
    cast(Any, instance).model = adapter
    audio = np.arange(3, dtype=np.float32)
    ranges = [(0, 1), (1, 2), (2, 3)]
    result = instance._transcribe_chunks(audio, sample_rate=1, ranges=ranges)
    assert [part.text for part in result] == ["chunk0", "chunk1", "chunk2"]
    assert adapter.calls == [3, 1, 2, 1, 1]

    class ArbitraryFailure:
        def __init__(self):
            self.calls = 0

        def transcribe(self, **_kwargs):
            self.calls += 1
            raise ValueError("bad transcript payload")

    broken = ArbitraryFailure()
    cast(Any, instance).model = broken
    with pytest.raises(ValueError, match="bad transcript"):
        instance._transcribe_chunks(audio, sample_rate=1, ranges=ranges)
    assert broken.calls == 1


def test_qwen_asr_fake_adapter_receives_the_effective_internal_batch_limit(monkeypatch):
    import ttml_fixer.services.transcriber as transcriber_module
    from ttml_fixer.services import model_registry

    captured = {}

    class ControlledASR:
        def __init__(self, max_inference_batch_size):
            self.max_inference_batch_size = max_inference_batch_size
            self.outer_batch_sizes = []
            self.internal_batch_sizes = []

        def transcribe(self, *, audio, language):
            del language
            self.outer_batch_sizes.append(len(audio))
            assert len(audio) <= self.max_inference_batch_size
            for start in range(0, len(audio), self.max_inference_batch_size):
                self.internal_batch_sizes.append(
                    len(audio[start : start + self.max_inference_batch_size])
                )
            return [SimpleNamespace(text="ok", language="English") for _ in audio]

    class Factory:
        @classmethod
        def from_pretrained(cls, _model_id, **kwargs):
            captured.update(kwargs)
            return ControlledASR(kwargs["max_inference_batch_size"])

    fake_package = types.ModuleType("qwen_asr")
    cast(Any, fake_package).Qwen3ASRModel = Factory
    monkeypatch.setitem(sys.modules, "qwen_asr", fake_package)
    monkeypatch.setattr(model_registry, "ensure_present", lambda _name: None)
    monkeypatch.setattr(transcriber_module.gpu_guard, "apply", lambda: None)
    monkeypatch.setattr(transcriber_module.gpu_guard, "release", lambda: None)
    monkeypatch.setattr(transcriber_module, "MOCK_MODE", False)

    instance = transcriber_module.Transcriber(device="cpu")
    instance.max_batch_items = 1
    instance.load()
    assert captured["max_inference_batch_size"] == 1
    assert captured["dtype"] is torch.float32

    instance._transcribe_chunks(
        np.zeros(4, dtype=np.float32),
        sample_rate=1,
        ranges=[(0, 1), (1, 2), (2, 3), (3, 4)],
    )
    assert instance.model.outer_batch_sizes == [1, 1, 1, 1]
    assert max(instance.model.internal_batch_sizes) == 1


def test_ctc_batches_respect_count_padded_size_and_token_plans(monkeypatch):
    import ttml_fixer.services.ctc_aligner as ctc_module

    monkeypatch.setattr(ctc_module, "CHUNK_SECONDS", 1.0)
    monkeypatch.setattr(ctc_module, "CTC_BATCH", 3)
    monkeypatch.setattr(ctc_module, "CTC_BATCH_MAX_SECONDS", 2.0)
    instance = ctc_module.CTCAligner(device="cpu")
    instance.device = "cpu"
    instance.dtype = torch.float32
    instance._inner_model = None
    instance._normalize = False
    instance._log_softmax = False
    instance._append_star = False

    class FakeBackbone:
        def __init__(self):
            self.calls = []

        def __call__(self, batch, lengths):
            self.calls.append((batch.shape[0], batch.shape[1]))
            return torch.zeros((batch.shape[0], batch.shape[1], 3)), lengths

    backbone = FakeBackbone()
    instance._inner_model = backbone
    emissions, offset_ms = instance._emissions(torch.zeros(35), sample_rate=10)

    assert offset_ms == 0.0
    assert backbone.calls == [(2, 10), (2, 10)]
    assert emissions.ndim == 2


def test_ctc_resource_retry_splits_only_after_a_real_resource_error(monkeypatch):
    import ttml_fixer.services.ctc_aligner as ctc_module

    monkeypatch.setattr(ctc_module, "CHUNK_SECONDS", 1.0)
    monkeypatch.setattr(ctc_module, "CTC_BATCH", 3)
    monkeypatch.setattr(ctc_module, "CTC_BATCH_MAX_SECONDS", 3.0)
    instance = ctc_module.CTCAligner(device="cpu")
    instance.device = "cpu"
    instance.dtype = torch.float32
    instance._normalize = False
    instance._log_softmax = False
    instance._append_star = False

    class OOMBackbone:
        def __init__(self):
            self.calls = []

        def __call__(self, batch, lengths):
            self.calls.append(batch.shape[0])
            if batch.shape[0] > 1:
                raise RuntimeError("CUDA out of memory")
            return torch.zeros((batch.shape[0], batch.shape[1], 3)), lengths

    backbone = OOMBackbone()
    instance._inner_model = backbone
    instance._emissions(torch.zeros(30), sample_rate=10)
    assert backbone.calls == [3, 1, 2, 1, 1]
