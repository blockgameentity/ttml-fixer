# `test_support` — reusable offline test infrastructure

Roadmap **R1.1–R1.3** deliverable.  Everything here is stdlib-first,
deterministic, offline, and cheap.  Later waves (R2–R7) **import this
package instead of hand-rolling fixtures**.

Hard rules enforced by this package (and by the guards it provides):

* No network access — ever.  `guard_offline()` fails the test on any
  socket/URL open.
* No model weights, no torch in required tests.  `guard_offline()` fails
  the test on importing a model stack or calling a weight-loading entry
  point.
* No songs.  All audio is generated PCM (DSP fixtures), never sung-word
  acoustic gold.
* Deterministic: no randomness anywhere; scripted fakes have ordered
  outcomes and monotonic operation IDs.

Run the infrastructure's own regression tests:

```bash
cd backend
TTML_FIXER_MOCK_MODELS=true TTML_FIXER_AUTO_DOWNLOAD=false \
TTML_FIXER_PRELOAD_MODELS=false uv run --frozen pytest -q \
  test_fixture_infra.py test_offline_fixtures.py -p no:cacheprovider
```

## Modules and public API

### `test_support.wav` — PCM WAV fixtures

16-bit little-endian PCM, built with stdlib `wave`.  Two builds with the
same arguments are byte-identical.

| API | Purpose |
|---|---|
| `WavSpec(sample_rate, channels, sample_width=2)` | PCM parameters; `seconds_to_frames` / `frames_to_seconds`. |
| `VARIANT_SPECS` / `variant_specs(rates, channels)` | The 8k/16k/44.1k × mono/stereo matrix. |
| `silence(spec, duration)` | Digital silence. |
| `impulses(spec, at_seconds, duration=None, amplitude=FULL_SCALE)` | Single-frame impulses at exact sample locations; `expected_samples` holds the frame indices. |
| `tone(spec, duration, frequency=440, amplitude=0.5)` | Deterministic sine, zero phase. |
| `alternating_activity(spec, cycles, on_duration, off_duration, ...)` | Tone-on / silence-off blocks; `events` mark each "on" span. |
| `padded(core, leading, trailing)` | Silence before/after a fixture; shifts events and `expected_samples`. |
| `concat(parts)` | Join fixtures of one spec, shifting events. |
| `WavFixture` | `data` (WAV bytes), `write(path)`, `spec`, `n_frames`, `expected_samples`, `events`. |
| `read_wav(source)` | Decode a fixture/bytes/path to `(spec, per_channel_samples)`. |
| `rms`, `nonzero_sample_indices` | DSP assertion helpers. |

`SignalEvent(kind, start_frame, end_frame, index, label)` records expected
signal locations **in frames** (start inclusive, end exclusive).  These are
DSP expectations of synthetic signals only.

### `test_support.fakes` — scriptable stage fakes

`FakeASR`, `FakeAligner`, `FakeSeparator`, `FakeDownloader`,
`FakeModelLoader`, all built on `ScriptedFake`:

* **Controlled outputs**: `fake.enqueue(returns(v), raises(exc), ...)` —
  FIFO per call; `fake.set_default(...)` for the tail; `fake.set_for({kwargs
  match}, outcome)` for per-argument behaviour ("return-this-then-raise" is
  `enqueue(returns(v), raises(exc))`).
* **Blocking events**: `blocks_until(event, then=returns(v))` — the call
  blocks on a `threading.Event` (with a fail-fast `FakeTimeout`).
* **Call recording**: `fake.calls` (`Call(op_id, method, args, kwargs)`),
  `fake.call_count`, `fake.calls_to(method)`, `fake.last_call()`.
* **Operation IDs**: deterministic `"<fake-name>.<n>"` per call; surfaced in
  outputs (`op_id` key) for cross-thread/process correlation.
* **Counters**: `FakeModelLoader.load_count/unload_count/resident`;
  `FakeDownloader.requested_urls` (proof no real URL was ever fetched).

### `test_support.clock` — deterministic time

* `FakeClock(start)`: `time()`, `monotonic()`, `advance(seconds)`,
  `sleep(seconds)` (never blocks — stands in for `time.sleep`).
* `TimedLease(clock, ttl)`: expiring lease with `acquire`/`renew`/`release`/
  `current`, ownership checks, `LeaseHeldError` / `LeaseExpiredError` /
  `LeaseOwnershipError`, and **fencing generations** (bumped on every
  acquire).  Demonstrates deterministic lease expiry now; rehearses the
  contract R2's job-store lease must implement.  (The GPU-stage lease in
  `ttml_fixer.services.lease` intentionally has no TTL.)

### `test_support.guard` — the offline guard

`guard_offline()` context manager, plus the `offline` / `offline_guard`
pytest fixtures (fixture files under `test_support/` are wired via
`backend/conftest.py`):

* `NetworkAccessViolation` on socket/`urllib` use.
* `BlockedImport` on importing torch/transformers/librosa/... 
  (`DEFAULT_BLOCKED_IMPORTS`).
* `WeightLoadViolation` on `torch.load` / `snapshot_download` / ... entry
  points (`DEFAULT_WEIGHT_LOADERS`) if somehow importable.

Proven by deliberate-violation tests in `test_fixture_infra.py`
(`test_deliberate_violation_*`) — a passing suite is evidence the guard is
armed.

### `test_support.loader` — isolated service-module imports

`load_service("result_cache")` / `load_service("lease")` load the real
stdlib-only service sources **without** executing `ttml_fixer/__init__`
(which imports the FastAPI app and torch).  Fresh module per call.

### `test_support.process` + `test_support.fake_worker` — real subprocesses

`run_worker("ok" | "fail" | "crash" | "exit", n | "sleep", s | "work",
result_file, ...)` spawns `fake_worker.py` under `sys.executable` and
returns a `WorkerResult` (pid, returncode, stdout/stderr, duration,
`json_lines()`).  `WorkerHandle(...).spawn()/kill()/wait()/wait_killed()`
for lifecycle tests; `wait_for_path(path, timeout)` for bounded polling.
Cross-platform: `kill()` only, no POSIX signals.

## Intended reuse in later waves

* **R2** (job store / artifacts): `TimedLease` + `FakeClock` for
  lease-renewal/fencing tests; `process.WorkerHandle` for crash/restart
  durability; `wav` fixtures for artifact payloads.
* **R3–R4** (API admission, CPU worker): `fakes` for stage isolation;
  `process` for real worker-process supervision tests; `guard` on every
  required test.
* **R5** (caching/single-flight): `load_service("result_cache")` patterns;
  duplicate-request dedup tests already show the shape.
* **R6–R7** (lyric/timing, budgeting): `wav` DSP fixtures with exact
  expected sample locations; `FakeAligner`/`FakeASR` controlled outputs.
