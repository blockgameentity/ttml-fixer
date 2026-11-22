"""Self-tests for the reusable ``test_support`` harness (roadmap R1.1-R1.2).

Covers the WAV fixture generators, the fakes, the fake clock / timed lease,
the standalone service loader, and the subprocess harness.  The offline
guard's own deliberate-violation tests live in
``test_fixture_infra_guard.py``.

Every test here runs under the ``offline_guard`` fixture, so a green run is
also evidence that fixture-based tests stay offline.  Everything is
stdlib-only: no torch, no network, no weights.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

from test_support import clock as clock_mod
from test_support import fakes, loader, process, wav

# Guard every test in this module: required tests must run offline.
pytestmark = pytest.mark.usefixtures("offline_guard")


# ---------------------------------------------------------------------------
# WAV fixtures
# ---------------------------------------------------------------------------


def test_wav_builds_are_byte_deterministic(tmp_path: Path) -> None:
    a = wav.impulses(wav.WavSpec(), at_seconds=[0.1, 0.5])
    b = wav.impulses(wav.WavSpec(), at_seconds=[0.1, 0.5])
    assert a.data == b.data
    assert a.expected_samples == b.expected_samples


@pytest.mark.parametrize("spec", wav.VARIANT_SPECS, ids=lambda s: f"{s.sample_rate}hz-{s.channels}ch")
def test_impulses_land_on_expected_sample_locations(spec: wav.WavSpec) -> None:
    fixture = wav.impulses(spec, at_seconds=[0.10, 0.50], duration=1.0)
    _, channels = wav.read_wav(fixture)
    for samples in channels:
        assert wav.nonzero_sample_indices(samples) == fixture.expected_samples
    assert fixture.expected_samples == (
        spec.seconds_to_frames(0.10),
        spec.seconds_to_frames(0.50),
    )
    assert fixture.n_frames == spec.sample_rate  # 1.0 s


@pytest.mark.parametrize("spec", wav.VARIANT_SPECS, ids=lambda s: f"{s.sample_rate}hz-{s.channels}ch")
def test_every_recipe_round_trips_through_wave_module(
    spec: wav.WavSpec, tmp_path: Path
) -> None:
    fixtures = {
        "silence": wav.silence(spec, duration=0.25),
        "tone": wav.tone(spec, duration=0.25),
        "impulses": wav.impulses(spec, at_seconds=[0.1], duration=0.25),
        "alt": wav.alternating_activity(spec, cycles=2, on_duration=0.05, off_duration=0.05),
    }
    for name, fixture in fixtures.items():
        path = fixture.write(tmp_path / f"{name}-{spec.sample_rate}-{spec.channels}.wav")
        assert path.stat().st_size > 44  # larger than a bare WAV header
        decoded_spec, channels = wav.read_wav(path)
        assert decoded_spec == spec
        assert len(channels) == spec.channels
        assert all(len(ch) == fixture.n_frames for ch in channels)
        # Every channel carries the same generated signal.
        assert all(ch == channels[0] for ch in channels)


def test_silence_has_zero_energy_and_tone_has_expected_rms() -> None:
    quiet = wav.silence(duration=0.5)
    _, channels = wav.read_wav(quiet)
    assert wav.rms(channels[0]) == 0.0

    loud = wav.tone(duration=0.5, frequency=440.0, amplitude=0.5)
    _, channels = wav.read_wav(loud)
    # RMS of a sine is peak/sqrt(2); allow generous rounding tolerance.
    expected = 0.5 * wav.FULL_SCALE / (2.0**0.5)
    assert abs(wav.rms(channels[0]) - expected) < 0.02 * wav.FULL_SCALE


def test_alternating_activity_events_match_signal_spans() -> None:
    fixture = wav.alternating_activity(
        cycles=3, on_duration=0.1, off_duration=0.1, frequency=440.0
    )
    _, channels = wav.read_wav(fixture)
    samples = channels[0]
    on_frames = fixture.spec.seconds_to_frames(0.1)
    off_frames = fixture.spec.seconds_to_frames(0.1)
    assert len(fixture.events) == 3
    for i, event in enumerate(fixture.events):
        assert event.kind == "activity"
        assert event.start_frame == i * (on_frames + off_frames)
        assert event.end_frame == event.start_frame + on_frames
        # On-span has energy, following off-span has none.
        assert wav.rms(samples[event.start_frame : event.end_frame]) > 0
        assert wav.rms(samples[event.end_frame : event.end_frame + off_frames]) == 0.0


def test_padding_shifts_expected_sample_locations() -> None:
    core = wav.impulses(wav.WavSpec(), at_seconds=[0.1], duration=0.5)
    padded = wav.padded(core, leading=0.25, trailing=0.25)
    shift = padded.spec.seconds_to_frames(0.25)
    assert padded.expected_samples == (core.expected_samples[0] + shift,)
    _, channels = wav.read_wav(padded)
    assert wav.nonzero_sample_indices(channels[0]) == padded.expected_samples
    assert padded.n_frames == core.n_frames + 2 * shift


def test_concat_joins_fixtures_and_shifts_expectations() -> None:
    head = wav.impulses(wav.WavSpec(), at_seconds=[0.1], duration=0.5)
    tail = wav.impulses(wav.WavSpec(), at_seconds=[0.1], duration=0.5)
    joined = wav.concat([head, tail])
    assert joined.n_frames == head.n_frames + tail.n_frames
    assert joined.expected_samples == (
        head.expected_samples[0],
        head.n_frames + tail.expected_samples[0],
    )


def test_wav_spec_validation_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        wav.WavSpec(sample_rate=0)
    with pytest.raises(ValueError):
        wav.WavSpec(channels=0)
    with pytest.raises(ValueError):
        wav.WavSpec(sample_width=3)
    with pytest.raises(ValueError):
        wav.impulses(wav.WavSpec(), at_seconds=[-0.1])
    with pytest.raises(ValueError):
        wav.impulses(wav.WavSpec(), at_seconds=[2.0], duration=1.0)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def test_fake_call_recording_and_operation_ids() -> None:
    asr = fakes.FakeASR()
    asr.transcribe(b"a")
    asr.transcribe(b"b", sample_rate=8000)

    assert asr.call_count == 2
    first, second = asr.calls
    assert first.op_id == "asr.1"
    assert second.op_id == "asr.2"
    assert first.kwargs["audio"] == b"a"
    assert first.kwargs["sample_rate"] == 16000
    assert second.kwargs["sample_rate"] == 8000
    assert asr.calls_to("transcribe") == [first, second]
    assert asr.last_call() is second


def test_fake_return_this_then_raise_script() -> None:
    aligner = fakes.FakeAligner()
    aligner.enqueue(fakes.returns({"words": ["x"]}), fakes.raises(RuntimeError("boom")))

    assert aligner.align(["x"], b"") == {"words": ["x"]}
    with pytest.raises(RuntimeError, match="boom"):
        aligner.align(["x"], b"")
    # Queue exhausted: falls back to the synthetic happy path.
    assert "words" in aligner.align(["x"], b"")


def test_fake_per_argument_failure_modes() -> None:
    sep = fakes.FakeSeparator()
    sep.set_for({"audio": b"broken"}, fakes.raises(ValueError("bad audio")))

    ok = sep.separate(b"fine")
    assert ok["vocals"] == b"fine"
    with pytest.raises(ValueError, match="bad audio"):
        sep.separate(b"broken")


def test_fake_blocking_outcome_waits_for_event() -> None:
    event = threading.Event()
    asr = fakes.FakeASR()
    asr.enqueue(fakes.blocks_until(event, fakes.returns({"words": ["late"]})))

    result: dict = {}
    thread = threading.Thread(target=lambda: result.update(asr.transcribe(b"x")))
    thread.start()
    # The call must be blocked: not finished until the event fires.
    thread.join(timeout=0.2)
    assert thread.is_alive()
    assert result == {}
    event.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result["words"] == ["late"]


def test_fake_downloader_records_urls_and_never_fetches() -> None:
    dl = fakes.FakeDownloader()
    payload = dl.download("https://example.invalid/audio")
    assert payload == b"fake-download:https://example.invalid/audio"
    assert dl.requested_urls == ["https://example.invalid/audio"]

    dest_ok = dl.download("https://example.invalid/other", dest=None)
    assert dest_ok  # bytes, no file


def test_fake_downloader_writes_dest_file(tmp_path: Path) -> None:
    dl = fakes.FakeDownloader()
    dest = tmp_path / "payload.bin"
    returned = dl.download("https://example.invalid/x", dest=str(dest))
    assert returned == str(dest)
    assert dest.read_bytes() == b"fake-download:https://example.invalid/x"


def test_fake_model_loader_counters_and_residency() -> None:
    loader = fakes.FakeModelLoader()
    handle = loader.load("asr")
    assert handle.name == "asr"
    assert handle.op_id == "model_loader.1"
    assert loader.is_loaded("asr")
    assert loader.resident == frozenset({"asr"})
    assert loader.total_loads == 1

    loader.unload("asr")
    assert not loader.is_loaded("asr")
    assert loader.total_unloads == 1

    # A scripted load failure leaves no residency behind.
    loader.enqueue(fakes.raises(RuntimeError("disk full")))
    with pytest.raises(RuntimeError):
        loader.load("aligner")
    assert not loader.is_loaded("aligner")
    assert loader.total_loads == 1


def test_fake_asr_and_aligner_outputs_are_controlled() -> None:
    asr = fakes.FakeASR(segments=[{"word": "one", "start": 0.0, "end": 0.5}])
    result = asr.transcribe(b"audio")
    assert result["text"] == "one"
    assert result["words"] == [{"word": "one", "start": 0.0, "end": 0.5}]
    assert result["op_id"] == "asr.1"

    aligner = fakes.FakeAligner(unit=1.0)
    aligned = aligner.align(["a", "b"], b"audio", start_at=2.0)
    assert aligned["words"] == [
        {"word": "a", "start": 2.0, "end": 3.0},
        {"word": "b", "start": 3.0, "end": 4.0},
    ]


# ---------------------------------------------------------------------------
# Fake clock and timed lease
# ---------------------------------------------------------------------------


def test_fake_clock_advances_deterministically() -> None:
    clk = clock_mod.FakeClock(start=100.0)
    assert clk.time() == 100.0
    assert clk.monotonic() == 100.0
    clk.sleep(2.5)  # must not block
    assert clk.time() == 102.5
    with pytest.raises(ValueError):
        clk.advance(-1)


def test_timed_lease_rejects_non_positive_ttl() -> None:
    with pytest.raises(ValueError):
        clock_mod.TimedLease(clock_mod.FakeClock(), ttl=0.0)


# ---------------------------------------------------------------------------
# Standalone service loader
# ---------------------------------------------------------------------------


def test_load_service_isolated_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    rc_a = loader.load_service("result_cache")
    rc_b = loader.load_service("result_cache")
    assert rc_a is not rc_b
    assert rc_a._SCHEMA == rc_b._SCHEMA
    monkeypatch.setattr(rc_a, "_SCHEMA", 999)  # must not leak into the other instance
    assert rc_b._SCHEMA != 999


def test_load_service_missing_module_raises() -> None:
    with pytest.raises(FileNotFoundError):
        loader.load_service("does_not_exist")


def test_loaded_result_cache_is_torch_free() -> None:
    # Loading the service standalone must not drag the model stack in.
    saved = sys.modules.pop("torch", None)
    try:
        loader.load_service("result_cache")
        assert "torch" not in sys.modules
    finally:
        if saved is not None:
            sys.modules["torch"] = saved


# ---------------------------------------------------------------------------
# Subprocess harness smoke (real OS process)
# ---------------------------------------------------------------------------


def test_process_harness_runs_real_worker_and_reports_pid() -> None:
    run = process.run_worker("ok", timeout=30)
    assert run.returncode == 0
    assert run.pid is not None and run.pid > 0
    lines = run.json_lines()
    assert lines and lines[0]["status"] == "ok"
    # The worker reports its own OS pid (>=1).  It may differ from the
    # spawned launcher's pid on Windows venvs (python.exe is a shim), so the
    # worker-reported pid is the authoritative process identity.
    assert lines[0]["pid"] >= 1
