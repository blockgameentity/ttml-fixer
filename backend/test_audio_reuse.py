"""Offline regression tests for bounded audio decoding and per-job reuse."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_support import wav
from ttml_fixer import config
from ttml_fixer.services import audio, separator


@pytest.fixture(autouse=True)
def _isolated_decode_pool():
    """Keep executor globals local to each test and join any decode thread."""
    old_executor = audio._executor
    if old_executor is not None:
        old_executor.shutdown(wait=True)
    audio._executor = None
    audio._decode_slots = None
    yield
    if audio._executor is not None:
        audio._executor.shutdown(wait=True)
    audio._executor = None
    audio._decode_slots = None


@pytest.mark.parametrize(
    "spec",
    [wav.WavSpec(8000, 1), wav.WavSpec(16000, 2), wav.WavSpec(44100, 2)],
)
def test_generated_wav_variations_decode_to_bounded_mono(spec: wav.WavSpec) -> None:
    fixture = wav.alternating_activity(
        spec, cycles=2, on_duration=0.06, off_duration=0.04
    )

    decoded = audio._decode_soundfile(fixture.data, target_sr=16000)

    assert decoded.ndim == 1
    assert decoded.dtype == np.float32
    assert abs(decoded.size - round(fixture.duration_seconds * 16000)) <= 2
    assert np.isfinite(decoded).all()


def test_homelab_cpu_profile_uses_central_decode_and_transfer_worker_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TTML_FIXER_PROFILE", "homelab-cpu")
    monkeypatch.setenv("TTML_FIXER_CPU_BUDGET", "12")
    monkeypatch.delenv("TTML_FIXER_TRANSFER_WORKERS", raising=False)
    monkeypatch.delenv("TTML_FIXER_DOWNLOAD_CONCURRENCY", raising=False)
    monkeypatch.delenv("TTML_FIXER_DECODE_WORKERS", raising=False)

    resolved = config.settings()
    assert resolved.decode_workers == 1
    assert resolved.transfer_workers == 2
    assert audio._decode_workers() == 1
    assert audio._get_executor()._max_workers == 1

    # The historical download env name remains an alias resolved centrally.
    monkeypatch.setenv("TTML_FIXER_DOWNLOAD_CONCURRENCY", "3")
    assert config.settings().transfer_workers == 3
    assert config.settings().sources["transfer_workers"] == "TTML_FIXER_DOWNLOAD_CONCURRENCY"


def test_input_byte_limit_is_checked_before_executor_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(audio, "_effective_decode_limits", lambda: (8, 900))

    with pytest.raises(audio.AudioLimitError, match="compressed audio input"):
        audio.load_audio(b"123456789", target_sr=16000)

    assert audio._executor is None


def test_soundfile_channel_metadata_is_checked_before_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSoundFile:
        samplerate = 16000
        channels = audio.MAX_AUDIO_CHANNELS + 1
        frames = 1

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def read(self, **_kwargs):
            raise AssertionError("oversized channel metadata must reject before read")

    monkeypatch.setattr(audio.sf, "SoundFile", lambda _source: FakeSoundFile())

    with pytest.raises(audio.AudioLimitError, match="channel count"):
        audio._decode_soundfile(b"fake", target_sr=16000)


@pytest.mark.parametrize(
    ("sample_rate", "channels", "frames", "target_sr", "max_seconds", "message"),
    [
        (192000, 1, 192000 * 900, 16000, 900, "expanded source audio"),
        (8000, 1, 8000 * 7200, 48000, 86400, "resampled audio"),
    ],
)
def test_sample_allocation_limits_reject_before_soundfile_read(
    monkeypatch: pytest.MonkeyPatch,
    sample_rate: int,
    channels: int,
    frames: int,
    target_sr: int,
    max_seconds: int,
    message: str,
) -> None:
    class FakeSoundFile:
        def __init__(self) -> None:
            self.samplerate = sample_rate
            self.channels = channels
            self.frames = frames

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def read(self, **_kwargs):
            raise AssertionError("oversized sample metadata must reject before read")

    monkeypatch.setattr(audio, "_effective_decode_limits", lambda: (1024, max_seconds))
    monkeypatch.setattr(audio.sf, "SoundFile", lambda _source: FakeSoundFile())

    with pytest.raises(audio.AudioLimitError, match=message):
        audio._decode_soundfile(b"fake", target_sr=target_sr)


def test_av_long_duration_metadata_rejects_before_tiny_frame_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame_materializations = 0

    class TinyFrame:
        samples = 1
        sample_rate = 16000

        def to_ndarray(self):
            nonlocal frame_materializations
            frame_materializations += 1
            return np.zeros((1, 1), dtype=np.float32)

    class FakeContainer:
        duration = None

        def __init__(self):
            self.closed = False
            self.decode_calls = 0
            self.streams = [
                SimpleNamespace(
                    type="audio",
                    duration=301,
                    time_base=1.0,
                    frames=None,
                    codec_context=SimpleNamespace(sample_rate=16000, channels=1),
                )
            ]

        def decode(self, _stream):
            self.decode_calls += 1
            return iter([TinyFrame()])

        def close(self):
            self.closed = True

    container = FakeContainer()
    monkeypatch.setattr(audio, "_effective_decode_limits", lambda: (1024, 300))
    monkeypatch.setattr(audio, "av", SimpleNamespace(
        open=lambda _source: container,
        time_base=1_000_000,
        AudioResampler=lambda **_kwargs: pytest.fail("duration preflight should run first"),
    ))
    monkeypatch.setattr(audio, "_AV_AVAILABLE", True)

    with pytest.raises(audio.AudioLimitError, match="301.000s exceeds the 300s limit"):
        audio._decode_av(b"tiny", target_sr=16000)

    assert container.closed
    assert container.decode_calls == 0
    assert frame_materializations == 0


def test_limit_error_from_av_is_not_hidden_by_soundfile_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback_calls = 0

    def decode_av(_data, _sample_rate):
        raise audio.AudioLimitError("too long")

    def decode_soundfile(_data, _sample_rate):
        nonlocal fallback_calls
        fallback_calls += 1
        return np.zeros(1, dtype=np.float32)

    monkeypatch.setattr(audio, "_AV_AVAILABLE", True)
    monkeypatch.setattr(audio, "_decode_av", decode_av)
    monkeypatch.setattr(audio, "_decode_soundfile", decode_soundfile)

    with pytest.raises(audio.AudioLimitError, match="too long"):
        audio._decode(b"small", target_sr=16000)
    assert fallback_calls == 0


def test_artifact_key_is_pure_canonical_and_config_sensitive() -> None:
    digest = audio.audio_content_hash(b"generated wav bytes")

    first = audio.audio_artifact_cache_key(digest, {"sr": 16000, "mono": True})
    same = audio.audio_artifact_cache_key(digest, {"mono": True, "sr": 16000})
    changed = audio.audio_artifact_cache_key(digest, {"mono": True, "sr": 44100})

    assert first == same
    assert first != changed
    with pytest.raises(ValueError, match="SHA-256"):
        audio.audio_artifact_cache_key("not-a-hash", {})
    with pytest.raises(ValueError, match="canonical JSON"):
        audio.audio_artifact_cache_key(digest, {"invalid": float("nan")})


def test_job_cache_decodes_and_separates_once_for_repeated_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = wav.tone(wav.WavSpec(16000, 1), duration=0.5)
    decode_calls = 0

    def fake_decode(_payload: bytes, target_sr: int) -> torch.Tensor:
        nonlocal decode_calls
        decode_calls += 1
        return torch.linspace(-0.5, 0.5, target_sr // 2, dtype=torch.float32)

    class CountingSeparator:
        cache_identity = "fake-demucs-v1"
        requested_device = "cpu"
        device = "cpu"
        dtype = torch.float32

        def __init__(self) -> None:
            self.calls = 0

        def separate(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
            self.calls += 1
            assert sample_rate == 16000
            return waveform * 0.5 + 0.125

    fake_separator = CountingSeparator()
    monkeypatch.setattr(audio, "load_audio", fake_decode)
    monkeypatch.setattr(separator, "enabled", lambda: True)

    cache = audio.AudioJobArtifacts("job-1")
    decoded, stem = cache.prepare(
        fixture.data, 16000, separator=fake_separator
    )
    assert cache.decode(fixture.data, 16000) is decoded
    assert isinstance(stem, separator.PreSeparatedAudio)

    # Repeated sentence windows are views into one separated representation;
    # neither decode nor separation is repeated and the cache stores no windows.
    first_window = stem.window(0, 120)
    second_window = stem.window(180, 350)
    assert first_window.numel() == 1920
    assert second_window.numel() == 2720
    assert first_window.untyped_storage().data_ptr() == stem.waveform.untyped_storage().data_ptr()
    assert second_window.untyped_storage().data_ptr() == stem.waveform.untyped_storage().data_ptr()
    assert cache.entry_count == 2

    # Explicitly passing the wrapper is idempotent and cannot invoke Demucs twice.
    assert cache.separate_vocals(stem, 16000, separator=fake_separator) is stem
    assert decode_calls == 1
    assert fake_separator.calls == 1

    # A raw sentence slice is not silently treated as the whole source/cache hit.
    with pytest.raises(ValueError, match="full decoded waveform"):
        cache.separate_vocals(decoded[0:100], 16000, separator=fake_separator)
    cache.close()
    assert cache.entry_count == 0
    with pytest.raises(RuntimeError, match="closed"):
        cache.decode(fixture.data, 16000)


def test_feature_artifacts_are_cached_by_content_and_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = wav.silence(wav.WavSpec(16000, 1), duration=0.1)
    monkeypatch.setattr(audio, "load_audio", lambda *_args: torch.zeros(1600))
    cache = audio.AudioJobArtifacts("feature-job")
    cache.decode(fixture.data)
    calls = 0

    def compute():
        nonlocal calls
        calls += 1
        return {"frames": 10}

    first = cache.get_feature("activity", {"frame_ms": 10}, compute)
    same = cache.get_feature("activity", {"frame_ms": 10}, compute)
    changed = cache.get_feature("activity", {"frame_ms": 20}, compute)

    assert first is same
    assert first is not changed
    assert calls == 2
    cache.close()


def test_job_artifacts_do_not_share_raw_audio_between_owners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = wav.silence(wav.WavSpec(16000, 1), duration=0.1)
    calls = 0

    def fake_decode(_payload: bytes, target_sr: int) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.zeros(target_sr // 10)

    monkeypatch.setattr(audio, "load_audio", fake_decode)
    owner_a = audio.AudioJobArtifacts("owner-a")
    owner_b = audio.AudioJobArtifacts("owner-b")

    a = owner_a.decode(fixture.data)
    b = owner_b.decode(fixture.data)

    assert calls == 2
    assert a is not b

    monkeypatch.setattr(separator, "enabled", lambda: True)

    class CountingSeparator:
        cache_identity = "owner-boundary-fake"
        requested_device = "cpu"
        device = "cpu"
        dtype = torch.float32

        def separate(self, waveform, _sample_rate):
            return waveform * 0.5 + 0.25

    stem = owner_a.separate_vocals(a, separator=CountingSeparator())
    with pytest.raises(ValueError, match="different job"):
        owner_b.separate_vocals(stem)
    owner_a.close()
    owner_b.close()


def test_separator_chunk_batches_are_bounded_with_tiny_fake_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(separator, "DEMUCS_SR", 100)
    monkeypatch.setattr(separator, "CHUNK_SECONDS", 1.0)
    monkeypatch.setattr(separator, "OVERLAP_SECONDS", 0.5)

    class CountingModel:
        def __init__(self) -> None:
            self.calls = 0
            self.max_batch = 0

        def __call__(self, batch: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            self.max_batch = max(self.max_batch, batch.shape[0])
            return batch.unsqueeze(1).repeat(1, 4, 1, 1)

    instance = separator.VocalSeparator(device="cpu")
    instance.model = CountingModel()
    instance._loaded = True
    source = torch.arange(500, dtype=torch.float32).reshape(1, 2, 250)

    output = instance._chunked_forward(source, vocal_index=0, batch_size=2)

    assert output.shape == (2, 250)
    assert torch.allclose(output, source[0], atol=1e-4)
    assert instance.model.calls == 2
    assert instance.model.max_batch == 2


def test_required_separation_failure_is_not_cached_or_replaced_by_mix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = wav.silence(wav.WavSpec(16000, 1), duration=0.1)
    waveform = torch.linspace(-1, 1, 1600)
    monkeypatch.setattr(audio, "load_audio", lambda *_args: waveform)
    monkeypatch.setattr(separator, "enabled", lambda: True)

    class FailingSeparator:
        cache_identity = "failing-separator"
        requested_device = "cpu"
        device = "cpu"
        dtype = torch.float32

        def __init__(self):
            self.calls = 0

        def separate(self, _waveform, _sample_rate):
            self.calls += 1
            raise RuntimeError("required separation failed")

    fake_separator = FailingSeparator()
    cache = audio.AudioJobArtifacts("job-failure")
    decoded = cache.decode(fixture.data)

    with pytest.raises(RuntimeError, match="required separation failed"):
        cache.separate_vocals(decoded, separator=fake_separator)
    assert fake_separator.calls == 1
    assert cache.entry_count == 1  # decoded mix only; no failed stem cached

    class MixReturningSeparator(FailingSeparator):
        def separate(self, mix, _sample_rate):
            self.calls += 1
            return mix

    mix_returner = MixReturningSeparator()
    with pytest.raises(RuntimeError, match="original full mix"):
        cache.separate_vocals(decoded, separator=mix_returner)
    assert mix_returner.calls == 1
    assert cache.entry_count == 1

    class InvalidStemSeparator(FailingSeparator):
        cache_identity = "non-finite-separator"

        def separate(self, mix, _sample_rate):
            self.calls += 1
            invalid = mix.clone()
            invalid[0] = float("nan")
            return invalid

    invalid_returner = InvalidStemSeparator()
    with pytest.raises(RuntimeError, match="non-finite samples"):
        cache.separate_vocals(decoded, separator=invalid_returner)
    assert invalid_returner.calls == 1
    assert cache.entry_count == 1
    cache.close()
