"""Regression coverage for automatic song-language detection and propagation."""

from __future__ import annotations

import asyncio
import io
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def _wav_bytes(seconds: int = 1, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(b"\x00\x00" * sample_rate * seconds)
    return buffer.getvalue()


def test_qwen_asr_auto_detects_and_retains_language(monkeypatch):
    from ttml_fixer.services import transcriber as module

    calls = []

    class FakeModel:
        def transcribe(self, **kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(text="こんにちは 世界", language="Japanese")]

    monkeypatch.setattr(module, "MOCK_MODE", False)
    service = module.Transcriber(device="cpu")
    service.model = FakeModel()
    service._loaded = True

    waveform = torch.zeros(16000, dtype=torch.float32)
    result = service.transcribe_result(waveform)

    assert result.text == "こんにちは 世界"
    assert result.language == "Japanese"
    assert calls[0]["language"] is None
    assert service.transcribe(waveform) == result.text


def test_chunked_song_uses_dominant_detected_language():
    from ttml_fixer.services.transcriber import Transcriber, TranscriptionResult

    parts = [
        TranscriptionResult("a very long english chorus", "English"),
        TranscriptionResult("another long english verse", "english"),
        TranscriptionResult("hola", "Spanish"),
    ]

    assert Transcriber._dominant_language(parts) == "English"


def test_forced_aligner_normalizes_detected_language_and_rejects_unsupported():
    from ttml_fixer.services.aligner import resolve_alignment_language

    assert resolve_alignment_language("ja") == "Japanese"
    assert resolve_alignment_language("CANTONESE") == "Cantonese"
    assert resolve_alignment_language("Japanese,English") == "Japanese"
    assert resolve_alignment_language(None) == "English"
    with pytest.raises(ValueError, match="does not support detected language 'Arabic'"):
        resolve_alignment_language("Arabic")


def test_audio_only_pipeline_passes_detected_language_to_aligner(monkeypatch):
    from ttml_fixer.services import aligner as aligner_module
    from ttml_fixer.services import formatter as formatter_module
    from ttml_fixer.services import pipeline
    from ttml_fixer.services import transcriber as transcriber_module
    from ttml_fixer.services.transcriber import TranscriptionResult

    alignment_calls = []

    class FakeTranscriber:
        _loaded = True

        def transcribe_result(self, waveform, sample_rate=16000):
            return TranscriptionResult("konnichiwa sekai", "Japanese")

        def unload(self):
            self._loaded = False

    class FakeAligner:
        _loaded = True

        def align(self, waveform, transcript, sample_rate=16000, language=None):
            alignment_calls.append((transcript, sample_rate, language))
            return [
                {"word": "konnichiwa", "start_ms": 0, "end_ms": 500},
                {"word": "sekai", "start_ms": 500, "end_ms": 1000},
            ]

        def unload(self):
            self._loaded = False

    class FakeFormatter:
        _loaded = True

        def format_ttml(self, *args, **kwargs):
            return "<tt />"

        def unload(self):
            self._loaded = False

    fake_transcriber = FakeTranscriber()
    fake_aligner = FakeAligner()
    fake_formatter = FakeFormatter()
    monkeypatch.setattr(transcriber_module, "get_transcriber", lambda *args, **kwargs: fake_transcriber)
    monkeypatch.setattr(aligner_module, "get_aligner", lambda *args, **kwargs: fake_aligner)
    monkeypatch.setattr(formatter_module, "get_formatter", lambda *args, **kwargs: fake_formatter)

    result = asyncio.run(pipeline.process_audio(_wav_bytes()))

    assert result.status.value == "completed", result.error
    assert result.provenance["detected_language"] == "Japanese"
    assert alignment_calls == [("konnichiwa sekai", 16000, "Japanese")]


def test_public_lyrics_pipeline_fails_closed_on_vocal_separation_error(monkeypatch):
    from ttml_fixer.services import aligner as aligner_module
    from ttml_fixer.services import pipeline

    class FailingAligner:
        _loaded = True

        def align(self, *args, **kwargs):
            raise aligner_module.VocalSeparationError(
                "Vocal separation failed; refusing to align the full mix"
            )

        def unload(self):
            self._loaded = False

    monkeypatch.setattr(aligner_module, "get_aligner", lambda: FailingAligner())
    monkeypatch.setattr(pipeline, "_reconcile_lyrics", lambda *args, **kwargs: None)

    result = asyncio.run(pipeline.process_audio(_wav_bytes(), lyrics="hello world"))

    assert result.status.value == "failed"
    assert "refusing to align the full mix" in (result.error or "")
