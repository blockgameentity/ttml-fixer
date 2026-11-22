"""Deterministic PCM WAV fixture generators (stdlib ``wave`` only).

These generators produce small, fully deterministic audio buffers for tests.
They are **DSP fixtures**: expected sample locations describe properties of
the generated signal (where an impulse sits, where activity starts), never
sung-word acoustic gold.  Nothing here downloads or decodes real media, and
nothing here is random — two builds with the same arguments always produce
byte-identical WAV files.

Sample formats
--------------
All fixtures are 16-bit signed little-endian PCM (``sampwidth=2``), the
lowest-common-denominator format every decoder handles.  Frames are
interleaved for multi-channel fixtures: every channel carries the same
signal unless a generator documents otherwise.

Typical use::

    from test_support import wav

    fixture = wav.impulses(
        wav.WavSpec(sample_rate=16000, channels=1),
        at_seconds=[0.10, 0.50, 0.90],
    )
    fixture.write(tmp_path / "impulses.wav")
    assert fixture.expected_samples == (1600, 8000, 14400)
"""

from __future__ import annotations

import io
import math
import struct
import wave
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "VARIANT_SPECS",
    "SignalEvent",
    "WavFixture",
    "WavSpec",
    "alternating_activity",
    "concat",
    "encode_wav",
    "impulses",
    "nonzero_sample_indices",
    "padded",
    "read_wav",
    "rms",
    "silence",
    "tone",
    "variant_specs",
]

#: Peak amplitude for full-scale 16-bit samples.
FULL_SCALE = 32767


@dataclass(frozen=True)
class WavSpec:
    """PCM parameters for a generated fixture.

    Args:
        sample_rate: Frames per second (e.g. 8000, 16000, 44100).
        channels: Channel count; the same signal is written to every channel.
        sample_width: Bytes per sample; fixed at 2 (16-bit PCM).
    """

    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.channels <= 0:
            raise ValueError(f"channels must be positive, got {self.channels}")
        if self.sample_width != 2:
            raise ValueError("only 16-bit PCM (sample_width=2) is supported")

    def seconds_to_frames(self, seconds: float) -> int:
        """Convert a duration in seconds to a whole number of frames."""
        return int(round(seconds * self.sample_rate))

    def frames_to_seconds(self, frames: int) -> float:
        return frames / self.sample_rate


#: The sample-rate / channel variations every fixture recipe can be run
#: against: 8k / 16k / 44.1k, mono and stereo.
VARIANT_SPECS: tuple[WavSpec, ...] = tuple(
    WavSpec(sample_rate=rate, channels=channels)
    for rate in (8000, 16000, 44100)
    for channels in (1, 2)
)


def variant_specs(
    rates: Sequence[int] = (8000, 16000, 44100),
    channels: Sequence[int] = (1, 2),
) -> tuple[WavSpec, ...]:
    """Return the requested spec variations (defaults to ``VARIANT_SPECS``)."""
    return tuple(
        WavSpec(sample_rate=rate, channels=ch) for rate in rates for ch in channels
    )


@dataclass(frozen=True)
class SignalEvent:
    """One expected event in a fixture, in frames.

    ``start_frame`` is inclusive and ``end_frame`` exclusive.  For impulses
    both are the impulse's frame index and ``index`` carries that frame.
    These are DSP expectations of the synthetic signal only.
    """

    kind: str
    start_frame: int
    end_frame: int
    index: int | None = None
    label: str = ""


@dataclass(frozen=True)
class WavFixture:
    """A generated WAV file plus the DSP expectations of its signal.

    Attributes:
        spec: The PCM parameters.
        data: Complete WAV file bytes.
        n_frames: Frame count (one frame = ``channels`` samples).
        expected_samples: Frame indices of expected impulses, if any.
        events: All expected signal events (impulses and activity spans).
    """

    spec: WavSpec
    data: bytes
    n_frames: int
    expected_samples: tuple[int, ...] = ()
    events: tuple[SignalEvent, ...] = field(default_factory=tuple)

    @property
    def duration_seconds(self) -> float:
        return self.spec.frames_to_seconds(self.n_frames)

    def write(self, path: Path | str) -> Path:
        """Write the WAV bytes to ``path`` and return it."""
        path = Path(path)
        path.write_bytes(self.data)
        return path


#: Anything :func:`read_wav` accepts: a fixture, raw WAV bytes, or a path.
SampleSource = WavFixture | bytes | Path | str


# ---------------------------------------------------------------------------
# Low-level encoding
# ---------------------------------------------------------------------------


def encode_wav(samples: Sequence[int], spec: WavSpec = WavSpec()) -> bytes:
    """Encode one channel of int16 samples as WAV bytes.

    The sample sequence is repeated on every channel of ``spec``.  Frames
    are written interleaved (per-frame, per-channel), which is what the WAV
    container stores — duplicating the whole sample block per channel would
    misalign the channels.
    """
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(spec.channels)
        handle.setsampwidth(spec.sample_width)
        handle.setframerate(spec.sample_rate)
        frames = b"".join(
            struct.pack("<h", _clamp16(s)) * spec.channels for s in samples
        )
        handle.writeframes(frames)
    return buf.getvalue()


def read_wav(source: SampleSource) -> tuple[WavSpec, list[list[int]]]:
    """Decode a WAV source into ``(spec, per_channel_samples)``.

    ``source`` may be a :class:`WavFixture`, raw WAV bytes, or a path.
    """
    if isinstance(source, WavFixture):
        source = source.data
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    with wave.open(stream, "rb") as wav_in:
        spec = WavSpec(
            sample_rate=wav_in.getframerate(),
            channels=wav_in.getnchannels(),
            sample_width=wav_in.getsampwidth(),
        )
        raw = wav_in.readframes(wav_in.getnframes())
    count = len(raw) // spec.sample_width
    flat = list(struct.unpack("<" + "h" * count, raw))
    per_channel = [flat[ch :: spec.channels] for ch in range(spec.channels)]
    return spec, per_channel


def rms(samples: Iterable[int]) -> float:
    """Root-mean-square of a sample sequence (0.0 for empty input)."""
    values = list(samples)
    if not values:
        return 0.0
    return math.sqrt(sum(v * v for v in values) / len(values))


def nonzero_sample_indices(samples: Iterable[int]) -> tuple[int, ...]:
    """Frame indices of every non-zero sample — handy for impulse checks."""
    return tuple(i for i, v in enumerate(samples) if v != 0)


# ---------------------------------------------------------------------------
# Fixture recipes
# ---------------------------------------------------------------------------


def silence(
    spec: WavSpec = WavSpec(),
    duration: float = 1.0,
    *,
    label: str = "silence",
) -> WavFixture:
    """Digital silence for ``duration`` seconds."""
    n = spec.seconds_to_frames(duration)
    return _finalize(spec, [0] * n, events=(), expected=(), label=label)


def impulses(
    spec: WavSpec = WavSpec(),
    at_seconds: Sequence[float] = (0.1, 0.5, 0.9),
    *,
    duration: float | None = None,
    amplitude: int = FULL_SCALE,
    label: str = "impulses",
) -> WavFixture:
    """Single-frame impulses at exact sample locations.

    ``at_seconds`` is converted to frame indices with
    :meth:`WavSpec.seconds_to_frames`, so the expected frame indices are
    exact and deterministic.  ``duration`` defaults to just past the last
    impulse.
    """
    frames = [spec.seconds_to_frames(t) for t in at_seconds]
    for t in at_seconds:
        if t < 0:
            raise ValueError(f"impulse time must be non-negative, got {t}")
    total = (
        spec.seconds_to_frames(duration)
        if duration is not None
        else (max(frames) + 1 if frames else 0)
    )
    if frames and max(frames) >= total:
        raise ValueError("impulse location falls outside the fixture duration")
    samples = [0] * total
    for f in frames:
        samples[f] = _clamp16(amplitude)
    events = tuple(
        SignalEvent(kind="impulse", start_frame=f, end_frame=f + 1, index=f)
        for f in frames
    )
    return _finalize(spec, samples, events=events, expected=tuple(frames), label=label)


def tone(
    spec: WavSpec = WavSpec(),
    duration: float = 1.0,
    *,
    frequency: float = 440.0,
    amplitude: float = 0.5,
    label: str = "tone",
) -> WavFixture:
    """A sine tone of ``frequency`` Hz for ``duration`` seconds.

    ``amplitude`` is a fraction of full scale in ``(0, 1]``.  The tone starts
    at zero phase so the waveform is reproducible sample-for-sample.
    """
    if not 0.0 < amplitude <= 1.0:
        raise ValueError(f"amplitude must be in (0, 1], got {amplitude}")
    if frequency <= 0:
        raise ValueError(f"frequency must be positive, got {frequency}")
    n = spec.seconds_to_frames(duration)
    peak = amplitude * FULL_SCALE
    samples = [
        int(round(peak * math.sin(2.0 * math.pi * frequency * i / spec.sample_rate)))
        for i in range(n)
    ]
    events = (
        (SignalEvent(kind="tone", start_frame=0, end_frame=n, label=label),) if n else ()
    )
    return _finalize(spec, samples, events=events, expected=(), label=label)


def alternating_activity(
    spec: WavSpec = WavSpec(),
    *,
    cycles: int = 3,
    on_duration: float = 0.25,
    off_duration: float = 0.25,
    frequency: float = 440.0,
    amplitude: float = 0.5,
    label: str = "alternating",
) -> WavFixture:
    """Alternating tone-on / tone-off blocks (activity and gaps).

    Each "on" block is a sine tone and each "off" block is digital silence.
    The returned events mark every "on" span, so tests can assert exactly
    where activity is expected to start and stop in sample coordinates.
    """
    if cycles <= 0:
        raise ValueError(f"cycles must be positive, got {cycles}")
    on_frames = spec.seconds_to_frames(on_duration)
    off_frames = spec.seconds_to_frames(off_duration)
    if on_frames <= 0 or off_frames <= 0:
        raise ValueError("on_duration/off_duration must span at least one frame")
    peak = amplitude * FULL_SCALE
    on_samples = [
        int(round(peak * math.sin(2.0 * math.pi * frequency * i / spec.sample_rate)))
        for i in range(on_frames)
    ]
    events: list[SignalEvent] = []
    samples: list[int] = []
    for cycle in range(cycles):
        start = len(samples)
        samples.extend(on_samples)
        events.append(
            SignalEvent(
                kind="activity",
                start_frame=start,
                end_frame=start + on_frames,
                label=f"{label}-on-{cycle}",
            )
        )
        samples.extend([0] * off_frames)
    return _finalize(spec, samples, events=tuple(events), expected=(), label=label)


def padded(
    core: SampleSource,
    *,
    leading: float = 0.25,
    trailing: float = 0.25,
    label: str = "padded",
) -> WavFixture:
    """Copy of ``core`` with silence prepended and appended.

    ``leading``/``trailing`` are durations in seconds.  When ``core`` is a
    :class:`WavFixture`, its events and expected sample locations are shifted
    by the leading padding so expectations stay exact.
    """
    spec, per_channel = read_wav(core)
    core_events: tuple[SignalEvent, ...] = ()
    core_expected: tuple[int, ...] = ()
    if isinstance(core, WavFixture):
        core_events = core.events
        core_expected = core.expected_samples
    shift = spec.seconds_to_frames(leading)
    tail = spec.seconds_to_frames(trailing)
    core_samples = per_channel[0]
    samples = [0] * shift + list(core_samples) + [0] * tail
    events = tuple(
        SignalEvent(
            kind=e.kind,
            start_frame=e.start_frame + shift,
            end_frame=e.end_frame + shift,
            index=e.index + shift if e.index is not None else None,
            label=e.label,
        )
        for e in core_events
    )
    expected = tuple(i + shift for i in core_expected)
    return _finalize(spec, samples, events=events, expected=expected, label=label)


def concat(parts: Sequence[SampleSource], *, label: str = "concat") -> WavFixture:
    """Concatenate fixtures (or WAV sources) sharing one spec, shifting events."""
    if not parts:
        raise ValueError("concat needs at least one part")
    spec, _ = read_wav(parts[0])
    samples: list[int] = []
    events: list[SignalEvent] = []
    expected: list[int] = []
    for part in parts:
        part_spec, per_channel = read_wav(part)
        if part_spec != spec:
            raise ValueError("all concatenated parts must share one WavSpec")
        offset = len(samples)
        samples.extend(per_channel[0])
        if isinstance(part, WavFixture):
            events.extend(
                SignalEvent(
                    kind=e.kind,
                    start_frame=e.start_frame + offset,
                    end_frame=e.end_frame + offset,
                    index=e.index + offset if e.index is not None else None,
                    label=e.label,
                )
                for e in part.events
            )
            expected.extend(i + offset for i in part.expected_samples)
    return _finalize(
        spec, samples, events=tuple(events), expected=tuple(expected), label=label
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _clamp16(value: int) -> int:
    return max(-FULL_SCALE - 1, min(FULL_SCALE, int(value)))


def _finalize(
    spec: WavSpec,
    samples: Sequence[int],
    *,
    events: tuple[SignalEvent, ...],
    expected: tuple[int, ...],
    label: str,
) -> WavFixture:
    data = encode_wav(samples, spec)
    return WavFixture(
        spec=spec,
        data=data,
        n_frames=len(samples),
        expected_samples=expected,
        events=events,
    )
