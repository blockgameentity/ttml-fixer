#!/usr/bin/env python3
"""Regression tests for the T3.3/T3.4 skip-work optimisations.

Runs in mock mode (no model downloads). Covers:

* T3.3 ``_align_sentence_segments``: per-sentence extraction (slicing/clamping)
  happens before any GPU inference, too-short segments fall back to even
  distribution, and word timings stay inside their sentence windows.
* T3.4 reconcile cache: an identical (lyrics, audio) retry skips the ASR pass
  and returns the same result; the cache can be disabled via env.
* T3.4 word-dense sentence skip: defaults OFF and only triggers for short,
  tightly-packed sentences.

Run with:  uv run python test_skip_work.py
"""

from __future__ import annotations

import asyncio
import importlib
import io
import os
import sys
import wave

os.environ["TTML_FIXER_MOCK_MODELS"] = "true"
os.environ["TTML_FIXER_CHECK_LYRICS"] = "true"

sys.path.insert(0, "src")

import torch

from ttml_fixer import constants as _constants

# Reloading rebinds module-level classes (e.g. ``EmptyAlignmentError``), which
# breaks exception identity for test modules that already imported them and
# makes results depend on collection order. Only reload when the flags are
# actually stale (constants was imported before this module set the env);
# when the effective configuration is already correct, reload is a no-op
# semantically and must be skipped to keep class identity stable.
if not _constants.MOCK_MODE:
    importlib.reload(_constants)
    for _module_name in (
        "ttml_fixer.services.aligner",
        "ttml_fixer.services.transcriber",
        "ttml_fixer.services.formatter",
    ):
        _module = sys.modules.get(_module_name)
        if _module is not None:
            importlib.reload(_module)

from ttml_fixer.services import pipeline
from ttml_fixer.services.audio import load_audio


def make_wav(sec=5, sr=16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * sr * sec)
    return buf.getvalue()


def expected_even(words, start_ms, end_ms):
    seg = (end_ms - start_ms) / len(words)
    out = []
    for i, word in enumerate(words):
        ws = int(start_ms + i * seg)
        we = int(start_ms + (i + 1) * seg) if i < len(words) - 1 else end_ms
        out.append({"word": word, "start_ms": ws, "end_ms": we})
    return out


def test_sentence_boundaries():
    wav = make_wav(5)
    sentences = [
        {"text": "hello world", "start_ms": 0, "end_ms": 2500},
        {"text": "test song", "start_ms": 2500, "end_ms": 5000},
    ]
    result = asyncio.run(pipeline.process_audio(wav, sentences=sentences))
    assert result.status.value == "completed", result.status
    words = result.words
    assert len(words) == 4, f"expected 4 words, got {len(words)}"
    for w in words:
        if w.word in ("hello", "world"):
            assert 0 <= w.start_ms < 2500, w
            assert w.end_ms <= 2500, w
        else:
            assert w.start_ms >= 2500, w
            assert w.end_ms <= 5000, w
    print("[PASS] sentence boundaries respected through pipeline")

    # Direct call: in mock mode the aligner returns an even distribution, so
    # the refactored path must equal the plain even-distribution output.
    waveform = load_audio(wav, 16000)
    direct = pipeline._align_sentence_segments(waveform, sentences, 16000)
    expected = []
    for s in sentences:
        expected.extend(expected_even(s["text"].split(), s["start_ms"], s["end_ms"]))
    assert [(w["word"], w["start_ms"], w["end_ms"]) for w in direct] == [
        (e["word"], e["start_ms"], e["end_ms"]) for e in expected
    ], (direct, expected)
    print("[PASS] _align_sentence_segments matches even distribution in mock mode")


def test_too_short_fallback():
    waveform = torch.zeros(16000 * 5)
    sentences = [
        {"text": "a b c d e f", "start_ms": 0, "end_ms": 100},  # <100ms => too short
        {"text": "ok words", "start_ms": 1000, "end_ms": 3000},
    ]
    result = pipeline._align_sentence_segments(waveform, sentences, 16000)
    words = [w["word"] for w in result]
    assert words == ["a", "b", "c", "d", "e", "f", "ok", "words"], words
    for w in result[:6]:
        assert 0 <= w["start_ms"] < w["end_ms"] <= 100, w
    print("[PASS] too-short sentence falls back to even distribution")


def _split_words(text: str) -> list[str]:
    """Split text into words with a plain (non-literal) ``str`` type."""
    return text.split()


def _count_transcribe_calls(fn):
    calls = {"n": 0}
    from ttml_fixer.services import transcriber as tr_mod

    orig = tr_mod.Transcriber.transcribe_result

    def counting(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)

    tr_mod.Transcriber.transcribe_result = counting
    try:
        return fn(calls)
    finally:
        tr_mod.Transcriber.transcribe_result = orig


def test_reconcile_cache_skips_asr():
    pipeline._reconcile_cache.clear()
    wav = make_wav(5)
    waveform = load_audio(wav, 16000)
    lyrics: str = "never gonna give you up"
    words = _split_words(lyrics)

    def run(calls):
        r1 = pipeline._reconcile_lyrics(words, lyrics, waveform, 16000)
        assert calls["n"] == 1, f"expected 1 ASR call, got {calls['n']}"
        r2 = pipeline._reconcile_lyrics(words, lyrics, waveform, 16000)
        assert calls["n"] == 1, f"cache should skip ASR, calls={calls['n']}"
        assert (r1 is None) == (r2 is None)
        if r1 is not None:
            assert r2 is not None
            assert r1.words == r2.words and r1.supported == r2.supported
        return r1

    _count_transcribe_calls(run)
    print("[PASS] reconcile cache skips the second ASR pass")


def test_reconcile_cache_off():
    pipeline._reconcile_cache.clear()
    os.environ["TTML_FIXER_CACHE_RECONCILE"] = "false"
    wav = make_wav(5)
    waveform = load_audio(wav, 16000)
    lyrics: str = "never gonna give you up"
    words = _split_words(lyrics)

    def run(calls):
        pipeline._reconcile_lyrics(words, lyrics, waveform, 16000)
        pipeline._reconcile_lyrics(words, lyrics, waveform, 16000)
        assert calls["n"] == 2, f"cache disabled => 2 ASR calls, got {calls['n']}"

    try:
        _count_transcribe_calls(run)
    finally:
        os.environ.pop("TTML_FIXER_CACHE_RECONCILE", None)
    print("[PASS] reconcile cache can be disabled via env")


def test_dense_refine_default_off():
    os.environ.pop("TTML_FIXER_SKIP_DENSE_REFINE", None)
    assert pipeline._skip_dense_refine_enabled() is False, "dense refine must default OFF"
    os.environ["TTML_FIXER_SKIP_DENSE_REFINE"] = "true"
    try:
        dense = [
            {"text": "hi", "start_ms": 0, "end_ms": 1000},
            {"text": "yo", "start_ms": 1010, "end_ms": 2000},
        ]  # avg 1 word, 10ms gaps => dense + tiny
        assert pipeline._sentences_are_word_dense(dense) is True
        many = [
            {"text": "a b c d e f g h", "start_ms": 0, "end_ms": 8000},
            {"text": "x y z", "start_ms": 8100, "end_ms": 12000},
        ]
        assert pipeline._sentences_are_word_dense(many) is False
        big_gap = [
            {"text": "hi", "start_ms": 0, "end_ms": 1000},
            {"text": "yo", "start_ms": 5000, "end_ms": 6000},  # 4s gap
        ]
        assert pipeline._sentences_are_word_dense(big_gap) is False
    finally:
        os.environ.pop("TTML_FIXER_SKIP_DENSE_REFINE", None)
    print("[PASS] dense-refine skip defaults off and predicate behaves")


def main():
    test_sentence_boundaries()
    test_too_short_fallback()
    test_reconcile_cache_skips_asr()
    test_reconcile_cache_off()
    test_dense_refine_default_off()
    print("\nALL T3.3/T3.4 TESTS PASSED")


if __name__ == "__main__":
    main()
