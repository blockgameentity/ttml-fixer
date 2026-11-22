"""Core behavior tests for the crash-safe artifact spool (roadmap R2.2-R2.4).

Exercises the real ``artifact_store`` source through the ``test_support``
harness: spool round trips, path safety, read pins, sweep/grace/references,
prune ordering (byte/count caps before TTL), reservations, stats, and the
filesystem-side reconciliation helper.  Fault injection (ENOSPC/EACCES,
crash-mid-put, disk reserve, malicious tokens) lives in
``test_artifact_store_faults.py``.

Everything is offline and deterministic.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_support import clock as clock_mod
from test_support import loader, wav

# Every test in this module must run offline: the guard fails the test on
# network access, model-stack imports, or weight loading.
pytestmark = pytest.mark.usefixtures("offline_guard")


@pytest.fixture()
def mod():
    """Fresh, isolated ``artifact_store`` module instance."""
    return loader.load_service("artifact_store")


@pytest.fixture()
def store(mod, tmp_path: Path):
    """A store with generous caps (cap-specific tests override this)."""
    return mod.ArtifactStore(tmp_path / "spool", spool_max_bytes=1 << 30, disk_reserve_bytes=0)


def _age(path: Path, seconds: float, now: float) -> None:
    """Set a file's mtime to ``now - seconds`` (deterministic ageing)."""
    stamp = now - seconds
    os.utime(path, (stamp, stamp))


# ---------------------------------------------------------------------------
# put_stream / open_read round trips
# ---------------------------------------------------------------------------


def test_put_stream_round_trip_wav_payload(mod, store) -> None:
    payload = wav.tone(wav.WavSpec(), duration=0.25).data
    ref = store.put_stream(payload, max_bytes=len(payload) + 10)

    assert ref.size == len(payload)
    assert ref.sha256 == hashlib.sha256(payload).hexdigest()
    assert ref.id.startswith("art-")
    assert ref.kind == "input"

    # Private randomized token, stored under the spool root.
    path = store.root / ref.path_token
    assert path.is_file()
    assert ref.path_token.startswith("objects/")
    assert path.read_bytes() == payload

    with store.open_read(ref) as reader:
        assert reader.read() == payload
    assert store.verify(ref) is True


def test_put_stream_accepts_file_and_iterable_sources(mod, store) -> None:
    from_file = store.put_stream(io.BytesIO(b"from-file"))
    from_iter = store.put_stream([b"ab", b"", b"cd"])

    assert (store.root / from_file.path_token).read_bytes() == b"from-file"
    assert (store.root / from_iter.path_token).read_bytes() == b"abcd"


def test_put_stream_empty_content_is_a_valid_artifact(mod, store) -> None:
    ref = store.put_stream(b"", max_bytes=0)
    assert ref.size == 0
    assert ref.sha256 == hashlib.sha256(b"").hexdigest()
    assert store.verify(ref) is True
    with store.open_read(ref) as reader:
        assert reader.read() == b""


def test_put_stream_rejects_non_bytes_source(mod, store) -> None:
    with pytest.raises(TypeError):
        store.put_stream([b"ok", "not-bytes"])
    assert store.stats().count == 0
    assert not any((store.root / "objects").rglob("*"))
    assert not any((store.root / "tmp").rglob("*"))


def test_open_read_missing_artifact_is_typed_error(mod, store) -> None:
    ref = store.put_stream(b"data", max_bytes=10)
    (store.root / ref.path_token).unlink()
    with pytest.raises(mod.ArtifactMissingError):
        store.open_read(ref)


# ---------------------------------------------------------------------------
# Artifact identity: opaque, non-guessable, no content dedup
# ---------------------------------------------------------------------------


def test_identical_content_produces_distinct_artifacts(mod, store) -> None:
    """Documented decision: no content-addressed dedup at this layer."""
    first = store.put_stream(b"same", max_bytes=10)
    second = store.put_stream(b"same", max_bytes=10)

    assert first.id != second.id
    assert first.path_token != second.path_token
    assert first.sha256 == second.sha256  # dedup is a higher layer's job
    assert store.stats().count == 2
    assert store.verify(first) and store.verify(second)


def test_artifact_ids_are_not_derived_from_content(mod, store) -> None:
    refs = {store.put_stream(b"x" * 64, max_bytes=64).id for _ in range(4)}
    assert len(refs) == 4


def test_concurrent_identical_puts_both_succeed_distinctly(mod, store) -> None:
    errors: list[BaseException] = []
    refs: list = []
    barrier = threading.Barrier(8)

    def writer() -> None:
        try:
            barrier.wait(timeout=10)
            refs.append(store.put_stream(b"identical content", max_bytes=100))
        except BaseException as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=writer) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert not errors
    assert len(refs) == 8
    assert len({ref.id for ref in refs}) == 8
    assert len({ref.path_token for ref in refs}) == 8
    assert store.stats().count == 8
    for ref in refs:
        assert store.verify(ref) is True


# ---------------------------------------------------------------------------
# Read pins: a file being read is never deleted
# ---------------------------------------------------------------------------


def test_read_pin_survives_sweep_until_released(mod, store) -> None:
    ref = store.put_stream(b"pinned", max_bytes=10)
    reader = store.open_read(ref)  # pin=True by default

    report = store.sweep([], grace_s=0, now=time.time() + 1000)
    assert report.deleted == ()
    assert report.kept_pinned == 1

    reader.close()  # releases the pin
    report = store.sweep([], grace_s=0, now=time.time() + 2000)
    assert report.deleted == (ref.path_token,)


def test_read_pin_survives_prune_caps_and_ttl(mod, store) -> None:
    now = 10_000.0
    ref = store.put_stream(b"pinned", max_bytes=10)
    _age(store.root / ref.path_token, seconds=500, now=now)
    reader = store.open_read(ref)

    report = store.prune(count_cap=0, byte_cap=0, ttl_s=1, now=now)
    assert report.deleted == ()
    assert (store.root / ref.path_token).is_file()

    reader.close()
    report = store.prune(count_cap=0, byte_cap=0, ttl_s=1, now=now)
    assert [entry.path_token for entry in report.deleted] == [ref.path_token]


def test_pins_are_refcounted_and_released_per_handle(mod, store) -> None:
    ref = store.put_stream(b"twice", max_bytes=10)
    first = store.open_read(ref)
    second = store.open_read(ref)

    # Closing one reader must not unpin the artifact while another is open.
    first.close()
    assert store.sweep([], grace_s=0, now=time.time() + 1).deleted == ()

    # ``ArtifactReader.close`` is idempotent: a second close is a no-op and
    # still must not release the pin owned by ``second``.
    first.close()
    assert store.sweep([], grace_s=0, now=time.time() + 2).deleted == ()

    second.close()
    report = store.sweep([], grace_s=0, now=time.time() + 3)
    assert report.deleted == (ref.path_token,)


def test_open_read_without_pin_returns_plain_handle(mod, store) -> None:
    ref = store.put_stream(b"nopin", max_bytes=10)
    handle = store.open_read(ref, pin=False)
    try:
        assert handle.read() == b"nopin"
    finally:
        handle.close()
    assert store.sweep([], grace_s=0, now=time.time() + 1).deleted == (ref.path_token,)


# ---------------------------------------------------------------------------
# verify: corrupt is a miss, never trusted
# ---------------------------------------------------------------------------


def test_verify_detects_tampered_content(mod, store) -> None:
    ref = store.put_stream(b"original", max_bytes=20)
    (store.root / ref.path_token).write_bytes(b"tampered!")
    assert store.verify(ref) is False


def test_verify_detects_truncated_content(mod, store) -> None:
    ref = store.put_stream(b"original", max_bytes=20)
    path = store.root / ref.path_token
    path.write_bytes(path.read_bytes()[:4])
    assert store.verify(ref) is False


def test_verify_missing_file_is_false(mod, store) -> None:
    ref = store.put_stream(b"gone", max_bytes=10)
    (store.root / ref.path_token).unlink()
    assert store.verify(ref) is False


# ---------------------------------------------------------------------------
# sweep: grace period, references, crash-reclaimable garbage
# ---------------------------------------------------------------------------


def test_sweep_respects_grace_period(mod, store) -> None:
    now = 50_000.0
    ref = store.put_stream(b"fresh", max_bytes=10)
    path = store.root / ref.path_token

    _age(path, seconds=50, now=now)
    assert store.sweep([], grace_s=100, now=now).deleted == ()  # still young

    _age(path, seconds=150, now=now)
    assert store.sweep([], grace_s=100, now=now).deleted == (ref.path_token,)


def test_sweep_keeps_referenced_artifacts(mod, store) -> None:
    now = 60_000.0
    ref = store.put_stream(b"referenced", max_bytes=20)
    _age(store.root / ref.path_token, seconds=1000, now=now)

    report = store.sweep([ref], grace_s=0, now=now)
    assert report.deleted == ()
    assert report.kept_referenced == 1

    # Bare path-token strings count as references too (job-store friendly).
    report = store.sweep([ref.path_token], grace_s=0, now=now)
    assert report.kept_referenced == 1

    # Unreferenced again -> reclaimed.
    assert store.sweep([], grace_s=0, now=now).deleted == (ref.path_token,)


def test_sweep_only_deletes_unreferenced_and_expired(mod, store) -> None:
    now = 70_000.0
    kept = store.put_stream(b"kept", max_bytes=10)
    old = store.put_stream(b"old", max_bytes=10)
    young = store.put_stream(b"young", max_bytes=10)
    _age(store.root / old.path_token, seconds=500, now=now)
    _age(store.root / young.path_token, seconds=5, now=now)

    report = store.sweep([kept], grace_s=100, now=now)
    assert report.deleted == (old.path_token,)
    assert report.deleted_bytes == old.size
    assert (store.root / kept.path_token).is_file()
    assert (store.root / young.path_token).is_file()


def test_crash_between_file_creation_and_db_commit_is_reclaimed(mod, store, tmp_path: Path) -> None:
    """Section 4.1-5: a put that lands without its database commit must stay
    unreferenced garbage that sweep() reclaims after the grace period —
    never a partially-visible artifact and never a permanent leak."""
    now = 80_000.0
    ref = store.put_stream(b"uncommitted", max_bytes=20)  # "crash" before DB row
    path = store.root / ref.path_token

    _age(path, seconds=10, now=now)
    assert store.sweep([], grace_s=3600, now=now).deleted == ()  # grace holds

    _age(path, seconds=4000, now=now)
    assert store.sweep([], grace_s=3600, now=now).deleted == (ref.path_token,)


def test_sweep_reclaims_stale_temp_garbage(mod, store) -> None:
    now = 85_000.0
    temp = store.root / "tmp" / ".partial-crashed"
    temp.write_bytes(b"half-written")
    _age(temp, seconds=50, now=now)

    assert store.sweep([], grace_s=100, now=now).deleted == ()
    report = store.sweep([], grace_s=10, now=now)
    assert report.deleted == ("tmp/.partial-crashed",)
    assert report.deleted_bytes == len(b"half-written")


# ---------------------------------------------------------------------------
# prune: byte/count caps FIRST, TTL is an age upper bound only
# ---------------------------------------------------------------------------


def test_prune_byte_cap_evicts_oldest_first(mod, store) -> None:
    now = 90_000.0
    refs = [store.put_stream(b"x" * 100, max_bytes=100) for _ in range(4)]
    for index, ref in enumerate(refs):
        _age(store.root / ref.path_token, seconds=400 - index * 10, now=now)

    report = store.prune(byte_cap=250, now=now)
    assert [entry.path_token for entry in report.deleted] == [
        refs[0].path_token,
        refs[1].path_token,
    ]
    assert {entry.reason for entry in report.deleted} == {"bytes"}
    assert report.bytes_after == 200
    assert report.count_after == 2


def test_prune_count_cap_evicts_oldest_first(mod, store) -> None:
    now = 91_000.0
    refs = [store.put_stream(b"x" * 10, max_bytes=10) for _ in range(4)]
    for index, ref in enumerate(refs):
        _age(store.root / ref.path_token, seconds=400 - index * 10, now=now)

    report = store.prune(count_cap=2, now=now)
    assert [entry.path_token for entry in report.deleted] == [
        refs[0].path_token,
        refs[1].path_token,
    ]
    assert {entry.reason for entry in report.deleted} == {"count"}
    assert report.count_after == 2


def test_prune_runs_caps_before_ttl_and_ttl_is_upper_bound_only(mod, store) -> None:
    now = 92_000.0
    refs = [store.put_stream(b"x" * 100, max_bytes=100) for _ in range(4)]
    ages = [500, 400, 300, 200]
    for ref, age in zip(refs, ages, strict=True):
        _age(store.root / ref.path_token, seconds=age, now=now)

    report = store.prune(count_cap=2, ttl_s=250, now=now)

    # Cap deletions happen first; TTL only removes what the caps left behind.
    assert [entry.reason for entry in report.deleted] == ["count", "count", "ttl"]
    assert [entry.path_token for entry in report.deleted] == [
        refs[0].path_token,
        refs[1].path_token,
        refs[2].path_token,
    ]
    # TTL is an upper bound, not a storage guarantee: the young survivor stays.
    assert report.count_after == 1
    assert (store.root / refs[3].path_token).is_file()


def test_prune_ttl_alone_is_an_age_upper_bound(mod, store) -> None:
    now = 93_000.0
    old = store.put_stream(b"old", max_bytes=10)
    young = store.put_stream(b"young", max_bytes=10)
    _age(store.root / old.path_token, seconds=900, now=now)
    _age(store.root / young.path_token, seconds=100, now=now)

    report = store.prune(ttl_s=500, now=now)
    assert [entry.path_token for entry in report.deleted] == [old.path_token]
    assert all(entry.reason == "ttl" for entry in report.deleted)


def test_prune_never_deletes_referenced_or_pinned(mod, store) -> None:
    now = 94_000.0
    referenced = store.put_stream(b"ref", max_bytes=10)
    pinned_ref = store.put_stream(b"pin", max_bytes=10)
    garbage = store.put_stream(b"junk", max_bytes=10)
    for ref in (referenced, pinned_ref, garbage):
        _age(store.root / ref.path_token, seconds=900, now=now)
    reader = store.open_read(pinned_ref)

    report = store.prune(count_cap=0, byte_cap=0, ttl_s=1, known_refs=[referenced], now=now)
    assert [entry.path_token for entry in report.deleted] == [garbage.path_token]
    assert report.protected == 2
    assert (store.root / referenced.path_token).is_file()
    assert (store.root / pinned_ref.path_token).is_file()
    reader.close()


def test_prune_stays_over_budget_when_everything_is_protected(mod, store) -> None:
    now = 95_000.0
    refs = [store.put_stream(b"x" * 100, max_bytes=100) for _ in range(2)]
    report = store.prune(byte_cap=10, known_refs=refs, now=now)
    assert report.deleted == ()
    assert report.bytes_after == 200  # honest: caps cannot be met
    assert report.protected == 2


# ---------------------------------------------------------------------------
# Reservations and stats (disk accounting for R3 admission)
# ---------------------------------------------------------------------------


def test_stats_track_bytes_count_and_reservations(mod, tmp_path: Path) -> None:
    store = mod.ArtifactStore(tmp_path / "spool", spool_max_bytes=1000, disk_reserve_bytes=0)
    ref = store.put_stream(b"x" * 300, max_bytes=300)
    assert store.stats() == mod.SpoolStats(bytes=300, count=1, reserved_bytes=0, reservations=0)

    reservation = store.reserve(200)
    assert store.stats() == mod.SpoolStats(bytes=300, count=1, reserved_bytes=200, reservations=1)
    store.release(reservation)
    assert store.stats() == mod.SpoolStats(bytes=300, count=1, reserved_bytes=0, reservations=0)
    assert store.verify(ref) is True


def test_reservations_count_against_the_spool_cap(mod, tmp_path: Path) -> None:
    store = mod.ArtifactStore(tmp_path / "spool", spool_max_bytes=1000, disk_reserve_bytes=0)
    store.put_stream(b"x" * 300, max_bytes=300)

    held = store.reserve(600)
    with pytest.raises(mod.SpoolCapacityError):
        store.reserve(200)  # 300 used + 600 held + 200 > 1000

    with held:  # context manager releases
        assert store.stats().reservations == 1
    assert store.stats().reservations == 0
    assert store.reserve(200).nbytes == 200


def test_reservation_size_must_be_non_negative(mod, store) -> None:
    with pytest.raises(ValueError):
        store.reserve(-1)


def test_spool_cap_rejects_writes_past_the_budget(mod, tmp_path: Path) -> None:
    store = mod.ArtifactStore(tmp_path / "spool", spool_max_bytes=1000, disk_reserve_bytes=0)
    store.put_stream(b"x" * 800, max_bytes=800)
    with pytest.raises(mod.SpoolCapacityError):
        store.put_stream(b"y" * 800, max_bytes=800)
    assert store.stats().count == 1  # only the first artifact exists


# ---------------------------------------------------------------------------
# Configuration bridges (env names mirror ttml_fixer.config)
# ---------------------------------------------------------------------------


def test_caps_default_from_canonical_env_names(mod, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TTML_FIXER_SPOOL_MAX_BYTES", "1000")
    monkeypatch.setenv("TTML_FIXER_DISK_RESERVE_BYTES", "0")
    store = mod.ArtifactStore(tmp_path / "spool")
    store.put_stream(b"x" * 900, max_bytes=900)
    with pytest.raises(mod.SpoolCapacityError):
        store.put_stream(b"y" * 200, max_bytes=200)


def test_invalid_env_cap_is_rejected(mod, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TTML_FIXER_SPOOL_MAX_BYTES", "not-a-number")
    with pytest.raises(ValueError):
        mod.ArtifactStore(tmp_path / "spool")


def test_from_settings_reads_resolved_config(mod, tmp_path: Path) -> None:
    settings = SimpleNamespace(
        spool_max_bytes=4096, disk_reserve_bytes=0, spool_dir=str(tmp_path / "s")
    )
    store = mod.ArtifactStore.from_settings(None, settings)
    assert store.root == tmp_path / "s"

    override = mod.ArtifactStore.from_settings(tmp_path / "explicit", settings)
    assert override.root == tmp_path / "explicit"
    with pytest.raises(mod.SpoolCapacityError):
        override.reserve(5000)


def test_default_spool_root_honours_env(mod, monkeypatch) -> None:
    monkeypatch.setenv("TTML_FIXER_SPOOL_DIR", "D:/state/spool-x")
    assert mod.default_spool_root() == Path("D:/state/spool-x").expanduser()


# ---------------------------------------------------------------------------
# Unicode / long paths and multi-chunk content
# ---------------------------------------------------------------------------


def test_unicode_root_and_multichunk_payload_round_trip(mod, tmp_path: Path) -> None:
    root = tmp_path / ("spool-ünicode-日本語-«çåfé»" + "-ζ-长目录名" * 3)
    store = mod.ArtifactStore(root, spool_max_bytes=1 << 30, disk_reserve_bytes=0)
    payload = ("歌词-αβγ-" * 1000).encode("utf-8") * 30  # multi-megabyte

    ref = store.put_stream(payload, max_bytes=len(payload))
    assert ref.size == len(payload)
    with store.open_read(ref) as reader:
        assert reader.read() == payload
    assert store.verify(ref) is True


def test_fake_clock_drives_default_now(mod, tmp_path: Path) -> None:
    clk = clock_mod.FakeClock(start=1000.0)
    store = mod.ArtifactStore(
        tmp_path / "spool",
        spool_max_bytes=1 << 20,
        disk_reserve_bytes=0,
        clock=clk.time,
    )
    ref = store.put_stream(b"clocked", max_bytes=10)
    path = store.root / ref.path_token

    # With no explicit `now`, the injected clock decides eligibility.
    assert store.sweep([], grace_s=100).deleted == ()
    _age(path, seconds=500, now=clk.time())
    assert store.sweep([], grace_s=100).deleted == (ref.path_token,)


# ---------------------------------------------------------------------------
# Reconciliation (filesystem side; pure, no job-store import)
# ---------------------------------------------------------------------------


def test_reconcile_classifies_missing_corrupt_unreferenced_and_temp(mod, store) -> None:
    ok = store.put_stream(b"good", max_bytes=10)
    bad = store.put_stream(b"bad!", max_bytes=10)
    stray = store.put_stream(b"stray", max_bytes=10)
    (store.root / bad.path_token).write_bytes(b"evil!!!")  # corrupt

    missing_ref = mod.ArtifactRef(
        id="art-missing", path_token="objects/ab/" + "a" * 40, sha256="0" * 64, size=7
    )
    temp = store.root / "tmp" / ".partial-x"
    temp.write_bytes(b"junk")

    report = mod.reconcile(store.root, [ok, bad, missing_ref])

    assert report.ok == (ok,)
    assert report.corrupt == (bad,)
    assert report.missing == (missing_ref,)
    assert report.unreferenced == (stray.path_token,)
    assert report.stale_temp == ("tmp/.partial-x",)


def test_reconcile_unsafe_expected_token_is_corrupt_not_an_error(mod, store) -> None:
    forged = mod.ArtifactRef(
        id="art-forged", path_token="../../etc/" + "hosts", sha256="0" * 64, size=1
    )
    report = mod.reconcile(store.root, [forged])
    assert report.corrupt == (forged,)
    assert report.missing == ()


def test_reconcile_classmethod_matches_module_function(mod, store) -> None:
    ref = store.put_stream(b"x", max_bytes=10)
    via_module = mod.reconcile(store.root, [ref])
    via_class = mod.ArtifactStore.reconcile(store.root, [ref])
    assert via_module == via_class
    assert via_module.ok == (ref,)


def test_reconcile_accepts_only_artifact_refs(mod, store) -> None:
    with pytest.raises(TypeError):
        mod.reconcile(store.root, [("id", "objects/ab/x", "0" * 64, 3)])
