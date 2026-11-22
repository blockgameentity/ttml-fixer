"""Pipeline integration tests for R7 per-job audio reuse (synthetic/offline)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import torch

from test_support import wav
from ttml_fixer.services import aligner, audio, formatter, pipeline, separator


def test_sentence_pipeline_decodes_and_separates_once_inside_gpu_lease(monkeypatch):
    counts = {"decode": 0, "separate": 0, "close": 0, "wrapped_segments": 0}
    lease_active = [False]
    fixture = wav.tone(wav.WavSpec(sample_rate=16000, channels=1), duration=2.0)

    class FakeSeparator:
        def separate(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
            assert lease_active[0], "separation must run inside the existing GPU lease"
            assert sample_rate == 16000
            counts["separate"] += 1
            return waveform * 0.5

    class FakeFormatter:
        def format_ttml(self, *_args, **_kwargs) -> str:
            return "<ttml />"

    monkeypatch.setenv("TTML_FIXER_SEPARATE_VOCALS", "true")
    monkeypatch.setattr(aligner, "MOCK_MODE", True)
    monkeypatch.setattr(separator, "get_separator", lambda: FakeSeparator())
    monkeypatch.setattr(formatter, "get_formatter", lambda: FakeFormatter())

    decode = audio.AudioJobArtifacts.decode
    close = audio.AudioJobArtifacts.close

    def count_decode(self, *args, **kwargs):
        counts["decode"] += 1
        return decode(self, *args, **kwargs)

    def count_close(self):
        counts["close"] += 1
        return close(self)

    monkeypatch.setattr(audio.AudioJobArtifacts, "decode", count_decode)
    monkeypatch.setattr(audio.AudioJobArtifacts, "close", count_close)

    @asynccontextmanager
    async def fake_lease(_stage: str):
        assert not lease_active[0]
        lease_active[0] = True
        try:
            yield
        finally:
            lease_active[0] = False

    monkeypatch.setattr(pipeline.lease, "gpu_lease", fake_lease)

    aligner_instance = aligner.get_aligner()
    original_batch = aligner_instance.align_batch

    def inspect_batch(
        segments,
        sample_rate=16000,
        language=None,
        *,
        pre_separated_segments=None,
        job_artifacts=None,
    ):
        wrappers = pre_separated_segments
        assert lease_active[0], "alignment must remain inside the existing GPU lease"
        assert wrappers is not None and len(wrappers) == len(segments)
        assert all(isinstance(item, separator.PreSeparatedAudio) for item in wrappers)
        assert all(item.job_id for item in wrappers)
        counts["wrapped_segments"] += len(wrappers)
        return original_batch(
            segments,
            sample_rate,
            language,
            pre_separated_segments=pre_separated_segments,
            job_artifacts=job_artifacts,
        )

    monkeypatch.setattr(aligner_instance, "align_batch", inspect_batch)

    result = asyncio.run(
        pipeline.process_audio(
            fixture.data,
            sentences=[
                {"text": "hello world", "start_ms": 0, "end_ms": 1000},
                {"text": "test song", "start_ms": 1000, "end_ms": 2000},
            ],
        )
    )

    assert result.status.value == "completed", result.error
    assert counts == {"decode": 1, "separate": 1, "close": 1, "wrapped_segments": 2}
    assert lease_active[0] is False
