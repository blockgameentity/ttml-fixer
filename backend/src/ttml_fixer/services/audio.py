"""Audio processing utilities with bounded decoding and per-job reuse.

Both PyAV and soundfile produce a mono ``float32`` waveform at ``target_sr``.
Compressed input size, declared/observed duration, channel count, sample rate,
and expanded sample storage are validated before large arrays are materialized.
The decoder executor follows the centralized deployment profile (one worker in
``homelab-cpu``), and its submission gate prevents an unbounded queue of pending
decode futures from retaining more uploads than the active slots.

:class:`AudioJobArtifacts` is an explicit, per-job cache for decoded audio,
separated stems, and derived features. It is intentionally never a process-wide
cache: construct one inside the owning child/job and call ``close()`` at the
job boundary to drop its references. Audio windows are views and are not kept
in the cache.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import soundfile as sf
import torch
import torchaudio

from .. import config as _config

if TYPE_CHECKING:
    from .separator import PreSeparatedAudio

#: Existing environment spelling, resolved centrally by :mod:`ttml_fixer.config`.
ENV_DECODE_WORKERS = "TTML_FIXER_DECODE_WORKERS"

#: Hard expanded-media safeguards, independent of compressed upload size.
MAX_AUDIO_CHANNELS = 8
MAX_SOURCE_SAMPLE_RATE = 192_000
MAX_TARGET_SAMPLE_RATE = 48_000
MAX_DECODED_SOURCE_BYTES = 512 * 1024 * 1024
MAX_DECODED_OUTPUT_BYTES = 256 * 1024 * 1024
_AUDIO_DECODE_SCHEMA = 1
_DEFAULT_JOB_CACHE_ENTRIES = 8


class AudioLimitError(ValueError):
    """The input exceeds a configured or hard decoded-audio resource limit."""


try:  # pragma: no cover - import guard
    import av

    _AV_AVAILABLE = True
except Exception:  # pragma: no cover - PyAV is optional
    av = None
    _AV_AVAILABLE = False


_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_decode_slots: threading.BoundedSemaphore | None = None


def _decode_workers() -> int:
    """Resolve decode concurrency through the profile/legacy config layer."""
    return int(_config.settings().decode_workers)


def _get_executor() -> ThreadPoolExecutor:
    """Lazily create the centrally configured, submission-bounded decode pool."""
    global _executor, _decode_slots
    workers = _decode_workers()
    if _executor is None or _decode_slots is None:
        with _lock:
            if _executor is None:
                _executor = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="audio-decode",
                )
            if _decode_slots is None:
                _decode_slots = threading.BoundedSemaphore(workers)
    # The lock publishes both globals together, including to callers that saw
    # the executor between its assignment and semaphore initialization.
    executor = _executor
    if executor is None:  # pragma: no cover - guarded initialization invariant
        raise RuntimeError("audio decode executor failed to initialize")
    return executor


def _effective_decode_limits() -> tuple[int, int]:
    settings = _config.settings()
    return int(settings.max_upload_bytes), int(settings.max_decoded_seconds)


def _validate_request(file_bytes: bytes, target_sr: int) -> tuple[int, int]:
    if not isinstance(file_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("audio input must be bytes-like")
    if isinstance(target_sr, bool) or not isinstance(target_sr, int):
        raise AudioLimitError("target sample rate must be an integer")
    if target_sr < 1 or target_sr > MAX_TARGET_SAMPLE_RATE:
        raise AudioLimitError(
            f"target sample rate must be in [1, {MAX_TARGET_SAMPLE_RATE}] Hz"
        )
    max_input_bytes, max_seconds = _effective_decode_limits()
    if len(file_bytes) > max_input_bytes:
        raise AudioLimitError(
            f"compressed audio input exceeds the {max_input_bytes}-byte limit"
        )
    return max_input_bytes, max_seconds


def _validate_audio_format(sample_rate: int, channels: int, target_sr: int) -> None:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 1:
        raise AudioLimitError("audio sample rate metadata is invalid")
    if sample_rate > MAX_SOURCE_SAMPLE_RATE:
        raise AudioLimitError(
            f"source sample rate exceeds the {MAX_SOURCE_SAMPLE_RATE}-Hz limit"
        )
    if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
        raise AudioLimitError("audio channel-count metadata is invalid")
    if channels > MAX_AUDIO_CHANNELS:
        raise AudioLimitError(
            f"audio channel count exceeds the {MAX_AUDIO_CHANNELS}-channel limit"
        )
    if target_sr < 1 or target_sr > MAX_TARGET_SAMPLE_RATE:
        raise AudioLimitError("target sample rate is outside the supported bounds")


def _validate_duration(seconds: float, max_seconds: int) -> None:
    if not math.isfinite(seconds) or seconds < 0:
        raise AudioLimitError("audio duration metadata is invalid")
    if seconds > max_seconds:
        raise AudioLimitError(
            f"decoded audio duration {seconds:.3f}s exceeds the {max_seconds}s limit"
        )


def _validate_frame_allocation(
    frames: int,
    sample_rate: int,
    channels: int,
    target_sr: int,
    max_seconds: int,
) -> None:
    """Check source and resampled allocation bounds before decoding the array."""
    _validate_audio_format(sample_rate, channels, target_sr)
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0:
        raise AudioLimitError("audio frame-count metadata is invalid")
    _validate_duration(frames / sample_rate, max_seconds)
    source_bytes = frames * channels * np.dtype(np.float32).itemsize
    if source_bytes > MAX_DECODED_SOURCE_BYTES:
        raise AudioLimitError(
            f"expanded source audio exceeds the {MAX_DECODED_SOURCE_BYTES}-byte limit"
        )
    output_samples = math.ceil(frames * target_sr / sample_rate) + 2
    output_bytes = output_samples * np.dtype(np.float32).itemsize
    if output_bytes > MAX_DECODED_OUTPUT_BYTES:
        raise AudioLimitError(
            f"resampled audio exceeds the {MAX_DECODED_OUTPUT_BYTES}-byte limit"
        )


def _validate_output_samples(samples: int, target_sr: int, max_seconds: int) -> None:
    if samples < 0:
        raise AudioLimitError("decoder produced an invalid sample count")
    # Two resampler tail samples are allowed; declared input duration itself is
    # still checked strictly before any decode/allocation.
    max_samples = min(
        MAX_DECODED_OUTPUT_BYTES // np.dtype(np.float32).itemsize,
        max_seconds * target_sr + 2,
    )
    if samples > max_samples:
        raise AudioLimitError(
            f"decoded output exceeds the {max_samples}-sample limit"
        )


def _soundfile_metadata(stream: Any, target_sr: int, max_seconds: int) -> tuple[int, int, int]:
    sample_rate = int(stream.samplerate)
    channels = int(stream.channels)
    frames = int(stream.frames)
    _validate_frame_allocation(frames, sample_rate, channels, target_sr, max_seconds)
    return sample_rate, channels, frames


def _decode_soundfile(file_bytes: bytes, target_sr: int) -> np.ndarray:
    """Decode + resample via soundfile after a metadata/allocation preflight."""
    _, max_seconds = _validate_request(file_bytes, target_sr)
    with sf.SoundFile(io.BytesIO(file_bytes)) as stream:
        sample_rate, channels, frames = _soundfile_metadata(
            stream, target_sr, max_seconds
        )
        # Metadata bounds the float32 allocation before SoundFile.read().
        audio_data = stream.read(dtype="float32", always_2d=True)
    if audio_data.shape[0] != frames or audio_data.shape[1] != channels:
        raise ValueError("decoded audio dimensions do not match validated metadata")
    if channels > 1:
        mono = audio_data.mean(axis=1, dtype=np.float32)
    else:
        mono = audio_data[:, 0]
    del audio_data

    waveform = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))
    del mono
    if sample_rate != target_sr:
        resampled = torchaudio.functional.resample(
            waveform.unsqueeze(0), sample_rate, target_sr
        ).squeeze(0)
        del waveform
        waveform = resampled
    _validate_output_samples(int(waveform.numel()), target_sr, max_seconds)
    audio = waveform.numpy().astype(np.float32, copy=False)
    del waveform
    return audio


def _av_stream_duration(container: Any, stream: Any) -> float | None:
    duration = getattr(stream, "duration", None)
    time_base = getattr(stream, "time_base", None)
    if duration is not None and time_base is not None:
        with np.errstate(all="ignore"):
            try:
                seconds = float(duration * time_base)
            except (TypeError, ValueError, OverflowError):
                seconds = float("nan")
        if math.isfinite(seconds):
            return seconds
    container_duration = getattr(container, "duration", None)
    if container_duration is not None:
        try:
            time_base = float(getattr(av, "time_base", 1_000_000))
            if time_base > 0:
                return float(container_duration) / time_base
        except (TypeError, ValueError, OverflowError):
            return None
    return None


def _av_channels(stream: Any) -> int | None:
    context = getattr(stream, "codec_context", None)
    channels = getattr(context, "channels", None)
    if channels is None:
        layout = getattr(context, "layout", None)
        layout_channels = getattr(layout, "channels", None)
        if layout_channels is not None:
            try:
                channels = len(layout_channels)
            except TypeError:
                channels = None
    try:
        return None if channels is None else int(channels)
    except (TypeError, ValueError, OverflowError):
        return None


def _decode_av(file_bytes: bytes, target_sr: int) -> np.ndarray:
    """Decode + resample via PyAV with metadata and streaming output checks."""
    _, max_seconds = _validate_request(file_bytes, target_sr)
    av_api = cast(Any, av)
    if av_api is None:
        raise RuntimeError("PyAV is unavailable")
    container = av_api.open(io.BytesIO(file_bytes))
    try:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("no audio stream found")
        context = getattr(stream, "codec_context", None)
        sample_rate = int(getattr(context, "sample_rate", 0) or 0)
        channels = _av_channels(stream)
        if not sample_rate or channels is None:
            raise ValueError("audio stream has incomplete sample-rate/channel metadata")
        _validate_audio_format(sample_rate, channels, target_sr)

        duration = _av_stream_duration(container, stream)
        if duration is not None:
            _validate_duration(duration, max_seconds)
        declared_frames = getattr(stream, "frames", None)
        if declared_frames:
            _validate_frame_allocation(
                int(declared_frames), sample_rate, channels, target_sr, max_seconds
            )
        elif duration is not None:
            _validate_frame_allocation(
                int(math.ceil(duration * sample_rate)),
                sample_rate,
                channels,
                target_sr,
                max_seconds,
            )

        # ``fltp`` + ``mono`` bounds the resampler's decoded representation to
        # one channel; chunks are capped by total samples before to_ndarray().
        resampler = av_api.AudioResampler(
            format="fltp", layout="mono", rate=target_sr
        )
        chunks: list[np.ndarray] = []
        source_frames = 0
        output_samples = 0

        def append_resampled(
            out_frame: Any,
            output_chunks: list[np.ndarray],
            previous_samples: int,
        ) -> int:
            count = getattr(out_frame, "samples", None)
            if count is None:
                raise ValueError("PyAV output frame has no sample-count metadata")
            count = int(count)
            _validate_output_samples(previous_samples + count, target_sr, max_seconds)
            array = out_frame.to_ndarray()
            if array.size > MAX_DECODED_OUTPUT_BYTES // np.dtype(np.float32).itemsize:
                raise AudioLimitError("one PyAV output frame exceeds the sample allocation limit")
            output_chunks.append(array)
            return previous_samples + count

        for frame in cast(Any, container).decode(stream):
            frame_samples = int(getattr(frame, "samples", 0) or 0)
            frame_rate = int(getattr(frame, "sample_rate", 0) or sample_rate)
            if frame_rate != sample_rate:
                raise ValueError("audio stream changed sample rate while decoding")
            source_frames += frame_samples
            _validate_frame_allocation(
                source_frames, sample_rate, channels, target_sr, max_seconds
            )
            for out_frame in resampler.resample(cast(Any, frame)):
                output_samples = append_resampled(out_frame, chunks, output_samples)
        for out_frame in resampler.resample(None):
            output_samples = append_resampled(out_frame, chunks, output_samples)
        if not chunks:
            raise ValueError("no audio decoded")
        audio = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
        del chunks
        if audio.ndim == 2:
            audio = audio[0]
        _validate_output_samples(int(audio.size), target_sr, max_seconds)
        return audio
    finally:
        container.close()


def _decode(file_bytes: bytes, target_sr: int) -> np.ndarray:
    """Decode via PyAV, falling back only for codec/decode errors."""
    _validate_request(file_bytes, target_sr)
    if _AV_AVAILABLE:
        try:
            return _decode_av(file_bytes, target_sr)
        except AudioLimitError:
            # Never allow fallback to bypass a resource-limit rejection.
            raise
        except Exception:
            # PyAV can reject unusual but otherwise soundfile-readable input.
            pass
    return _decode_soundfile(file_bytes, target_sr)


def load_audio(file_bytes: bytes, target_sr: int = 16000) -> torch.Tensor:
    """Load a bounded mono float32 waveform at ``target_sr``.

    The decode pool is initialized from ``config.settings().decode_workers``;
    the CPU profile therefore uses one decode worker. Calls acquire a bounded
    slot before submission so the executor cannot accumulate an unbounded
    backlog of queued upload buffers.
    """
    _validate_request(file_bytes, target_sr)
    executor = _get_executor()
    slots = _decode_slots
    if slots is None:  # pragma: no cover - executor/slot creation is atomic
        raise RuntimeError("audio decode pool failed to initialize its slots")
    with slots:
        audio = executor.submit(_decode, file_bytes, target_sr).result()
    return torch.from_numpy(audio)


def audio_content_hash(content: bytes | bytearray | memoryview) -> str:
    """Pure SHA-256 identity for an immutable audio payload."""
    return hashlib.sha256(content).hexdigest()


def audio_artifact_cache_key(content_hash: str, config: Mapping[str, Any]) -> str:
    """Pure deterministic key from source-content hash plus effective config."""
    digest = str(content_hash).lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError("content_hash must be a 64-character SHA-256 hex digest")
    try:
        config_json = json.dumps(
            config,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        config_data = json.loads(config_json)
    except (TypeError, ValueError) as exc:
        raise ValueError("artifact config must be canonical JSON data") from exc
    payload = json.dumps(
        {"schema": 1, "content_sha256": digest, "config": config_data},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AudioJobArtifacts:
    """Bounded artifact/feature memo scoped to exactly one child/job.

    It can hold up to ``max_entries`` keyed outputs (decoded waveform, vocal
    stem wrapper, or compact features). The lock makes a same-key computation
    single-flight inside this job. Instances never share their values or locks;
    no raw audio crosses job/owner boundaries through a global cache.
    """

    def __init__(self, job_id: str, *, max_entries: int = _DEFAULT_JOB_CACHE_ENTRIES):
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("AudioJobArtifacts requires a non-empty job_id")
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries < 1
            or max_entries > _DEFAULT_JOB_CACHE_ENTRIES
        ):
            raise ValueError(
                f"max_entries must be an integer in [1, {_DEFAULT_JOB_CACHE_ENTRIES}]"
            )
        self.job_id = job_id
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._lock = threading.RLock()
        self._source_content_hash: str | None = None
        self._decoded_audio: torch.Tensor | None = None
        self._decoded_target_sr: int | None = None
        self._closed = False

    @property
    def source_content_hash(self) -> str | None:
        with self._lock:
            return self._source_content_hash

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("audio job artifact cache is closed")

    def get_or_create(
        self,
        kind: str,
        content_hash: str,
        config: Mapping[str, Any],
        factory: Callable[[], Any],
    ) -> Any:
        """Return a per-job artifact, computing once for (kind, hash, config)."""
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("artifact kind must be a non-empty string")
        key = (kind, audio_artifact_cache_key(content_hash, config))
        with self._lock:
            self._ensure_open()
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
            value = factory()
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            return value

    def decode(self, file_bytes: bytes, target_sr: int = 16000) -> torch.Tensor:
        """Decode this job's input once for each (content, target-rate) pair."""
        _validate_request(file_bytes, target_sr)
        digest = audio_content_hash(file_bytes)
        with self._lock:
            self._ensure_open()
            if self._source_content_hash not in (None, digest):
                raise ValueError("one AudioJobArtifacts instance may own only one audio input")
            if self._decoded_target_sr not in (None, target_sr):
                raise ValueError(
                    "one AudioJobArtifacts instance may own only one decoded sample rate"
                )
            self._source_content_hash = digest
            self._decoded_target_sr = target_sr
        waveform = self.get_or_create(
            "decoded_audio",
            digest,
            {"target_sr": target_sr, "decoder_schema": _AUDIO_DECODE_SCHEMA},
            lambda: load_audio(file_bytes, target_sr),
        )
        with self._lock:
            self._decoded_audio = waveform
        return waveform

    def prepare(
        self,
        file_bytes: bytes,
        target_sr: int = 16000,
        *,
        separator: Any = None,
    ) -> tuple[torch.Tensor, PreSeparatedAudio]:
        """Decode and separate the job's full input once, returning both artifacts.

        Sentence/refinement code should slice the returned pre-separated stem,
        not call separation again on each raw-mix window.
        """
        waveform = self.decode(file_bytes, target_sr)
        vocals = self.separate_vocals(
            waveform, target_sr, separator=separator
        )
        return waveform, vocals

    def get_feature(
        self,
        name: str,
        config: Mapping[str, Any],
        factory: Callable[[], Any],
        *,
        content_hash: str | None = None,
    ) -> Any:
        """Cache one derived feature without retaining any generated windows."""
        with self._lock:
            self._ensure_open()
            source_hash = content_hash or self._source_content_hash
        if source_hash is None:
            raise ValueError("decode an input or pass content_hash before caching features")
        return self.get_or_create(f"feature:{name}", source_hash, config, factory)

    def separate_vocals(
        self,
        waveform: Any,
        sample_rate: int = 16000,
        *,
        separator: Any = None,
        content_hash: str | None = None,
    ):
        """Return this job's cached :class:`PreSeparatedAudio` vocal artifact."""
        from . import separator as separator_mod

        with self._lock:
            self._ensure_open()
            source_hash = content_hash or self._source_content_hash
            if (
                content_hash is not None
                and self._source_content_hash is not None
                and content_hash != self._source_content_hash
            ):
                raise ValueError("separation content hash does not match this job's input")
            if (
                self._decoded_target_sr is not None
                and sample_rate != self._decoded_target_sr
            ):
                raise ValueError("separation sample rate does not match decoded job audio")
            if (
                not isinstance(waveform, separator_mod.PreSeparatedAudio)
                and self._decoded_audio is not None
                and waveform is not self._decoded_audio
            ):
                raise ValueError(
                    "separate the job's full decoded waveform; pass windows of the "
                    "returned PreSeparatedAudio instead of re-separating slices"
                )
        if source_hash is None:
            raise ValueError("decode an input or pass content_hash before separation")
        return separator_mod.separate_for_job(
            waveform,
            sample_rate,
            job_cache=self,
            source_content_hash=source_hash,
            separator=separator,
        )

    def close(self) -> None:
        """Release the cache's audio/stem/feature references at job completion."""
        with self._lock:
            self._entries.clear()
            self._decoded_audio = None
            self._decoded_target_sr = None
            self._closed = True

    def __enter__(self) -> AudioJobArtifacts:
        with self._lock:
            self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


def get_audio_duration(waveform: torch.Tensor, sample_rate: int) -> float:
    """Return audio duration in seconds."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    return waveform.shape[0] / sample_rate


def save_audio(waveform: torch.Tensor, sample_rate: int) -> bytes:
    """Save waveform as WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, waveform.numpy(), sample_rate, format="WAV")
    buf.seek(0)
    return buf.read()
