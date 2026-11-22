"""R1.5 generated timing/order/bounds property tests.

Timing values in these tests are *timing-property fixtures*, not sung-word
acoustic gold: they only pin ordering, bounded-span, and monotonicity
invariants of the alignment/reconciliation helpers. All generators are
deterministic and seeded. Nothing touches the network or model weights, and
this file never imports torch (audio buffers are numpy arrays or plain
objects; the functions under them are duck-typed at runtime).

Known-bad cases owned by roadmap R6 (see ROADMAP.md §3 and R6 items) were
pinned with ``xfail(strict=True)`` in R1.5 and are now repaired (R6 part 1);
the former xfails are regular regression tests:

* ``test_reconcile_count_mismatch_marks_redistributed_timings_as_synthetic``
  -> R6.1/R6.2 hidden even-spacing success path: replaced by explicit
  model/subword-to-display-token mapping; redistributed rows carry explicit
  non-acoustic provenance.
* ``test_reconcile_equal_count_retains_uncertainty_and_provenance_fields``
  -> R6.4 rebuilding only word/start/end dictionaries: all evidence keys are
  retained and lexical mismatches are labelled.
* ``test_reversed_sentence_window_must_not_emit_reversed_or_out_of_window_spans``
  -> R6.6 duration/order constraint enforcement: reversed windows are clamped
  into their own ``[min, max]`` span, corrections recorded.
"""

from __future__ import annotations

import random
from typing import Any, cast

import numpy as np
import pytest

from ttml_fixer.models import TokenState
from ttml_fixer.services import pipeline
from ttml_fixer.services.aligner import Aligner, EmptyAlignmentError, evenly_distribute
from ttml_fixer.services.formatter import _safe_timing

# The pipeline helpers below are duck-typed at runtime: they only use
# ``.shape[0]`` and slicing on the waveform (numpy works) and this test never
# imports torch. The aliases keep the intentional non-torch inputs out of the
# torch.Tensor annotation check.
_prepare_segments = cast(Any, pipeline._prepare_sentence_segments)
_align_segments = cast(Any, pipeline._align_sentence_segments)

SEEDS = [0, 1, 2, 3, 5, 8, 13, 21]
TOTAL_MS = 4000

#: Word pool deliberately includes repeated tokens, Unicode, punctuation and
#: empty/whitespace tokens so order-preservation cannot pass by accident.
WORD_POOL = [
    "la", "la", "la", "la",
    "hello", "world", "café", "文", "Я", "\U0001f600",
    "don't", "I'm", "U.S.A.", "word.", "<tag>", "a&b", '"quoted"',
    "", " ",
]

#: Rows the aligner would plausibly return: different spelling/casing than the
#: display words, so zipping order vs. spelling can be distinguished.
MODEL_TOKEN_POOL = ["la", "LA", "la", "La", "hello", "héllo", "world", "word", "word.", "<TAG>", "a&B"]


def gen_words(rng: random.Random, count: int) -> list[str]:
    return [rng.choice(WORD_POOL) for _ in range(count)]


def gen_model_rows(rng: random.Random, count: int) -> list[dict]:
    rows = []
    for _ in range(count):
        rows.append({
            "word": rng.choice(MODEL_TOKEN_POOL),
            "start_ms": int(rng.randint(0, TOTAL_MS - 100)),
            "end_ms": int(rng.randint(0, TOTAL_MS)),
        })
    return rows


def gen_bounded_timings(
    rng: random.Random, count: int, total_ms: int = TOTAL_MS, *, metadata: bool = False
) -> list[dict]:
    """Strictly ordered, non-overlapping, bounded timing fixtures."""
    assert 2 * count <= total_ms + 1
    cuts = sorted(rng.sample(range(total_ms + 1), 2 * count))
    rows = []
    for i in range(count):
        row = {
            "word": f"tok{i}",
            "start_ms": cuts[2 * i],
            "end_ms": cuts[2 * i + 1],
        }
        if metadata:
            row.update({
                "confidence": round(rng.random(), 3),
                "uncertainty_ms": float(rng.randint(5, 60)),
                "source_experts": ["qwen", "ctc"][: rng.randint(1, 2)],
                "was_clamped": bool(rng.getrandbits(1)),
                "provenance": {"extractor": "fixture_v1", "index": i},
            })
        rows.append(row)
    return rows


def assert_rows_bounded(rows: list[dict], lo: int, hi: int) -> None:
    for i, row in enumerate(rows):
        assert lo <= row["start_ms"] <= row["end_ms"] <= hi, f"row {i} out of bounds: {row}"
    for a, b in zip(rows, rows[1:], strict=False):
        assert a["end_ms"] <= b["start_ms"], f"rows not monotonic: {a} then {b}"


# ---------------------------------------------------------------------------
# evenly_distribute: the named synthetic fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_evenly_distribute_preserves_generated_word_order_and_repeats(seed):
    rng = random.Random(seed)
    for case in range(20):
        words = gen_words(rng, rng.randint(1, 12))
        rows = evenly_distribute(words, TOTAL_MS, start_ms=0)
        assert [row["word"] for row in rows] == words, f"seed={seed} case={case}"


@pytest.mark.parametrize("seed", SEEDS)
def test_evenly_distribute_spans_are_bounded_contiguous_and_monotonic(seed):
    rng = random.Random(seed)
    for case in range(20):
        count = rng.randint(1, 12)
        words = [f"w{i}" for i in range(count)]
        start_ms = rng.randint(0, TOTAL_MS)
        rows = evenly_distribute(words, TOTAL_MS, start_ms=start_ms)
        assert_rows_bounded(rows, start_ms, TOTAL_MS)
        for a, b in zip(rows, rows[1:], strict=False):
            assert a["end_ms"] == b["start_ms"], f"seed={seed} case={case}: not contiguous"
        if words:
            assert rows[-1]["end_ms"] == TOTAL_MS


# ---------------------------------------------------------------------------
# Aligner._reconcile: order, bounds, and the two known R6 defects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_reconcile_equal_count_preserves_generated_word_identity_and_order(seed):
    rng = random.Random(seed)
    for case in range(20):
        words = gen_words(rng, rng.randint(1, 12))
        timings = gen_model_rows(rng, len(words))
        out = Aligner._reconcile(timings, words, TOTAL_MS)
        assert [row["word"] for row in out] == words, f"seed={seed} case={case}"
        for i, (src, row) in enumerate(zip(timings, out, strict=True)):
            assert row["start_ms"] == src["start_ms"], f"seed={seed} case={case} row={i}"
            assert row["end_ms"] == src["end_ms"], f"seed={seed} case={case} row={i}"


@pytest.mark.parametrize("seed", SEEDS)
def test_reconcile_count_mismatch_keeps_order_and_spans_within_aligned_span(seed):
    """Count mismatch is mapped explicitly (R6.1): whatever the mapping does,
    it must preserve word order and emit bounded, monotonic spans inside the
    aligned span when its input timings are well-formed timing fixtures. An
    empty acoustic result is not redistributable: it fails explicitly (R6.2).
    """
    rng = random.Random(seed)
    for case in range(20):
        n_words = rng.randint(1, 10)
        words = gen_words(rng, n_words)
        n_rows = rng.choice([0, 1, max(1, n_words - 1), n_words + 1])
        timings = gen_bounded_timings(rng, n_rows)
        if not timings:
            # R6.2: empty/irrecoverable acoustic results fail explicitly with
            # a typed error instead of becoming hidden even-spacing.
            with pytest.raises(EmptyAlignmentError):
                Aligner._reconcile(timings, words, TOTAL_MS)
            continue
        out = Aligner._reconcile(timings, words, TOTAL_MS)
        assert [row["word"] for row in out] == words, f"seed={seed} case={case}"
        span_start = timings[0]["start_ms"]
        span_end = max(t["end_ms"] for t in timings)
        assert_rows_bounded(out, span_start, span_end)


def test_reconcile_count_mismatch_marks_redistributed_timings_as_synthetic():
    words = ["one", "two", "three"]
    timings = [{"word": "onetwo", "start_ms": 100, "end_ms": 400}]
    out = Aligner._reconcile(timings, words, 1000)
    marker_keys = {
        "provenance", "synthetic", "is_sung", "source_experts",
        "token_state", "uncertainty_ms", "was_clamped",
    }
    assert out, "reconciliation must return rows or raise"
    assert all(
        any(key in row for key in marker_keys) for row in out
    ), f"unmarked even-spacing rows presented as genuine alignment: {out}"


def test_reconcile_equal_count_retains_uncertainty_and_provenance_fields():
    rng = random.Random(99)
    words = [f"w{i}" for i in range(6)]
    timings = gen_bounded_timings(rng, len(words), metadata=True)
    out = Aligner._reconcile(timings, words, TOTAL_MS)
    for i, (src, row) in enumerate(zip(timings, out, strict=True)):
        retained = set(src) - {"word"}
        assert retained <= set(row), (
            f"row {i} lost evidence keys {sorted(retained - set(row))}"
        )
        assert row["start_ms"] == src["start_ms"]
        assert row["end_ms"] == src["end_ms"]
        assert row["token_mapping"]["kind"] == "positional"


# ---------------------------------------------------------------------------
# Explicit model/subword -> display-token mapping (R6.1)
# ---------------------------------------------------------------------------


def test_reconcile_merged_model_token_splits_span_with_synthetic_labels():
    words = ["one", "two", "three"]
    timings = [{"word": "onetwo", "start_ms": 100, "end_ms": 400}]
    out = Aligner._reconcile(timings, words, 1000)
    assert [row["word"] for row in out] == words
    # The merged model token subdivides its acoustic span between its display
    # tokens; the subdivision boundaries are synthetic, the span itself is
    # acoustic evidence (100..400) and is recorded as such.
    assert out[0]["start_ms"] == 100 and out[0]["end_ms"] == 250
    assert out[1]["start_ms"] == 250 and out[1]["end_ms"] == 400
    for row in out[:2]:
        assert row["synthetic"] is True
        assert row["token_mapping"]["synthetic_boundaries"] is True
        assert row["token_mapping"]["kind"] == "merged_model_token"
        assert row["provenance"]["acoustic_span_ms"] == [100, 400]
    # The unmapped token keeps its own explicit non-acoustic row.
    assert out[2]["synthetic"] is True
    assert out[2]["token_mapping"]["kind"] == "unmapped"
    assert out[2]["start_ms"] == out[2]["end_ms"] == 400


def test_reconcile_split_model_tokens_merge_into_one_display_token():
    words = ["hello"]
    timings = [
        {"word": "hel", "start_ms": 0, "end_ms": 120, "confidence": 0.9},
        {"word": "lo", "start_ms": 120, "end_ms": 250, "confidence": 0.8},
    ]
    out = Aligner._reconcile(timings, words, 1000)
    assert len(out) == 1
    row = out[0]
    assert row["word"] == "hello"
    assert row["start_ms"] == 0 and row["end_ms"] == 250
    assert row["token_mapping"]["kind"] == "model_subtokens"
    assert row["token_mapping"]["model_tokens"] == ["hel", "lo"]
    # Union boundaries come from acoustic rows: not synthetic.
    assert row.get("synthetic") is not True
    # First sub-token evidence is retained on the merged row.
    assert row["confidence"] == 0.9


def test_reconcile_repeated_tokens_keep_positional_identity():
    words = ["la", "la", "la"]
    timings = [
        {"word": "la", "start_ms": 0, "end_ms": 100},
        {"word": "la", "start_ms": 100, "end_ms": 200},
    ]
    out = Aligner._reconcile(timings, words, 1000)
    assert [row["word"] for row in out] == ["la", "la", "la"]
    assert out[0] is not out[1] and out[1] is not out[2]
    assert_rows_bounded(out, 0, 200)
    # Repeated display tokens map to distinct positions with distinct spans.
    spans = {(row["start_ms"], row["end_ms"]) for row in out}
    assert len(spans) >= 2
    assert out[-1]["token_mapping"]["kind"] == "unmapped"


def test_reconcile_partial_mapping_retains_uncertainty_instead_of_even_spread():
    words = ["alpha", "beta", "gamma"]
    timings = [
        {
            "word": "alpha",
            "start_ms": 1000,
            "end_ms": 1200,
            "confidence": 0.9,
            "provenance": {"extractor": "fixture_v1"},
        },
        {"word": "beta", "start_ms": 1300, "end_ms": 1500, "confidence": 0.8},
    ]
    out = Aligner._reconcile(timings, words, 2000)
    assert [row["word"] for row in out] == words
    # Mapped tokens keep the model's acoustic evidence untouched.
    assert out[0]["start_ms"] == 1000 and out[0]["end_ms"] == 1200
    assert out[0]["confidence"] == 0.9
    assert out[0]["provenance"]["extractor"] == "fixture_v1"
    assert out[1]["start_ms"] == 1300 and out[1]["end_ms"] == 1500
    # The unmapped token is explicitly non-acoustic: never a genuine claim.
    assert out[2]["synthetic"] is True
    assert out[2]["non_acoustic"] is True
    assert out[2]["token_state"] == TokenState.UNCERTAIN.value
    assert out[2]["uncertainty_ms"] > 0
    assert out[2]["token_mapping"]["kind"] == "unmapped"


def test_reconcile_same_count_different_words_keeps_uncertainty():
    """Same count does not mean the same words (R6.1): the positional mapping
    verifies spelling and labels lexical mismatches instead of claiming
    verified alignment."""
    words = ["hello", "world"]
    timings = [
        {"word": "hello", "start_ms": 0, "end_ms": 100},
        {"word": "zebra", "start_ms": 100, "end_ms": 200},
    ]
    out = Aligner._reconcile(timings, words, 1000)
    assert [row["word"] for row in out] == words
    assert out[0]["token_mapping"]["lexical"] == "exact"
    assert out[0].get("token_state") is None
    assert out[1]["token_mapping"]["lexical"] == "mismatch"
    assert out[1]["token_state"] == TokenState.UNCERTAIN.value
    assert out[1]["uncertainty_ms"] > 0
    # Timings are kept verbatim on the positional path.
    assert out[1]["start_ms"] == 100 and out[1]["end_ms"] == 200


def test_reconcile_contractions_and_unicode_match_by_normalisation():
    words = ["don't", "café", "文"]
    timings = [
        {"word": "dont", "start_ms": 0, "end_ms": 100},
        {"word": "cafe", "start_ms": 100, "end_ms": 200},
        {"word": "文", "start_ms": 200, "end_ms": 300},
    ]
    out = Aligner._reconcile(timings, words, 1000)
    # Display spelling/punctuation survives verbatim.
    assert [row["word"] for row in out] == words
    assert out[0]["token_mapping"]["lexical"] == "normalized_match"
    assert out[1]["token_mapping"]["lexical"] == "normalized_match"
    assert out[2]["token_mapping"]["lexical"] == "exact"
    for row in out:
        assert row.get("token_state") != TokenState.UNCERTAIN.value


def test_reconcile_empty_and_irrecoverable_acoustic_results_raise_typed_error():
    # R6.2: empty results fail explicitly instead of becoming hidden spacing.
    with pytest.raises(EmptyAlignmentError):
        Aligner._reconcile([], ["one", "two"], 1000)
    # Every model row unusable (non-finite spans) is the same failure.
    with pytest.raises(EmptyAlignmentError):
        Aligner._reconcile(
            [
                {"word": "a", "start_ms": float("nan"), "end_ms": float("nan")},
                {"word": "b", "start_ms": float("inf"), "end_ms": 10},
            ],
            ["one", "two", "three"],
            1000,
        )
    # No display tokens: nothing to map.
    assert Aligner._reconcile([], [], 1000) == []


# ---------------------------------------------------------------------------
# formatter._safe_timing: the rendering-side garbage boundary
# ---------------------------------------------------------------------------

GARBAGE_VALUES = [
    None, "", "abc", "12.7", "-3.2", True, False,
    float("nan"), float("inf"), float("-inf"),
    -5, 0, 10**12, {"x": 1}, [], object(), 3.9,
]


def test_safe_timing_is_total_for_generated_garbage_inputs():
    """Garbage in -> canonical interval out, or an explicit conversion error.

    _safe_timing must never *return* a negative, inverted, or non-integer
    span. An explicit TypeError/ValueError/OverflowError is an acceptable
    safe failure (it prevents rendering), garbage emission is not.
    """
    for start_raw in GARBAGE_VALUES:
        for end_raw in GARBAGE_VALUES:
            word = {"word": "w", "start_ms": start_raw, "end_ms": end_raw}
            try:
                start, end = _safe_timing(word)
            except (TypeError, ValueError, OverflowError):
                continue
            assert isinstance(start, int) and isinstance(end, int), word
            assert start >= 0, word
            assert start < end, word
    # Missing keys must still yield a canonical interval.
    start, end = _safe_timing({})
    assert 0 <= start < end


# ---------------------------------------------------------------------------
# lyric_check.redistribute: order, markers, placement geometry
# ---------------------------------------------------------------------------

UNSUMG_MARKERS = {"unsung": True, "is_sung": False, "token_state": "unsung"}


def test_redistribute_reinserts_repeated_and_unsung_tokens_in_order():
    from ttml_fixer.services.lyric_check import reconcile, redistribute

    # Repeated chorus tokens around a four-word run that is never sung.
    words = ["la", "la", "la", "x", "y", "z", "w", "la", "la", "la"]
    rec = reconcile(words, "la la la la la la")
    assert rec.unsung_runs == [(3, 7)]
    sung = [i for i, ok in enumerate(rec.supported) if ok]
    timings = [
        {"word": words[i].upper(), "start_ms": j * 300, "end_ms": j * 300 + 250,
         "confidence": 0.5, "provenance": "fixture"}
        for j, i in enumerate(sung)
    ]
    out = redistribute(timings, rec)

    assert [row["word"] for row in out] == words  # order + repeats preserved
    assert len(out) == len(words)
    for i, row in enumerate(out):
        if rec.supported[i]:
            # Sung words keep their input timing evidence untouched.
            assert row["start_ms"] == timings[sung.index(i)]["start_ms"]
            assert row["confidence"] == 0.5
            assert row["provenance"] == "exact_transcript_match"
            assert row["token_state"] == TokenState.SUNG.value
        else:
            for key, value in UNSUMG_MARKERS.items():
                assert row[key] == value, (i, row)
            assert row["end_ms"] == row["start_ms"] + 200
            assert row["uncertainty_ms"] == 200.0


def test_redistribute_is_monotonic_when_unsung_runs_fit_the_gaps():
    from ttml_fixer.services.lyric_check import reconcile, redistribute

    # Leading, middle and trailing unsung runs (>= MIN_RUN words so they are
    # not rescued as short ASR-noise runs) around three sung words with wide
    # gaps (>= 200 ms per unsung word plus margin).
    words = [
        "L1", "L2", "L3", "L4", "a",
        "M1", "M2", "M3", "M4", "b", "c",
        "T1", "T2", "T3", "T4",
    ]
    rec = reconcile(words, "a b c")
    assert rec.unsung_runs == [(0, 4), (5, 9), (11, 15)]
    timings = [
        {"word": "a", "start_ms": 1000, "end_ms": 1100},
        {"word": "b", "start_ms": 3000, "end_ms": 3100},
        {"word": "c", "start_ms": 5000, "end_ms": 5100},
    ]
    out = redistribute(timings, rec)
    assert [row["word"] for row in out] == words
    for a, b in zip(out, out[1:], strict=False):
        assert a["start_ms"] <= a["end_ms"], (a, b)
        assert a["end_ms"] <= b["start_ms"], (a, b)
    # Sung words are never displaced.
    sung_positions = [4, 9, 10]
    for j, i in enumerate(sung_positions):
        assert out[i]["start_ms"] == timings[j]["start_ms"]


@pytest.mark.parametrize("seed", SEEDS)
def test_redistribute_supported_rows_keep_generated_input_evidence(seed):
    from ttml_fixer.services.lyric_check import Reconciliation, redistribute

    rng = random.Random(seed)
    for _case in range(10):
        count = rng.randint(1, 8)
        words = [f"w{i}" for i in range(count)]
        timings = gen_bounded_timings(rng, count, metadata=True)
        rec = Reconciliation(words, [True] * count)
        out = redistribute(timings, rec)
        assert [row["word"] for row in out] == words
        for src, row in zip(timings, out, strict=True):
            assert set(src) - {"word"} <= set(row), sorted(set(src) - set(row))


# ---------------------------------------------------------------------------
# pipeline sentence windows: clamping, even windows, sentence-edge cases
# ---------------------------------------------------------------------------


class _RecordingAligner:
    """Fake aligner returning per-segment rows with optional overshoot."""

    def __init__(self, overshoot_ms: int = 0):
        self.overshoot_ms = overshoot_ms
        self.calls: list[int] = []

    def align_batch(self, segments, sample_rate=16000):
        del sample_rate
        self.calls.append(len(segments))
        out = []
        for _segment, segment_text in segments:
            words = segment_text.split()
            rows = []
            for i, word in enumerate(words):
                last = i == len(words) - 1
                rows.append({
                    "word": word.upper(),
                    "start_ms": i * 300 - (self.overshoot_ms if i == 0 else 0),
                    "end_ms": i * 300 + 250 + (self.overshoot_ms if last else 0),
                })
            out.append(rows)
        return out


def test_sentence_clamp_keeps_words_inside_ordered_windows_and_in_order():
    sentences = [
        {"text": "alpha beta", "start_ms": 1000, "end_ms": 4000},
        {"text": "gamma delta", "start_ms": 5000, "end_ms": 5500},
    ]
    prepared = [
        (["alpha", "beta"], "SEG", 1000, 4000, None),
        (["gamma", "delta"], "SEG", 5000, 5500, None),
    ]
    fake = _RecordingAligner(overshoot_ms=400)
    import ttml_fixer.services.aligner as aligner_mod
    original = aligner_mod.get_aligner
    aligner_mod.get_aligner = lambda model_id=None: fake
    try:
        out = _align_segments(None, sentences, 16000, prepared=prepared)
    finally:
        aligner_mod.get_aligner = original

    assert [row["word"] for row in out] == ["ALPHA", "BETA", "GAMMA", "DELTA"]
    assert_rows_bounded(out[:2], 1000, 4000)
    assert_rows_bounded(out[2:], 5000, 5500)
    for a, b in zip(out, out[1:], strict=False):
        assert a["start_ms"] <= b["start_ms"]


def test_short_and_empty_sentences_use_even_windows_or_are_skipped():
    waveform = np.zeros(16000 * 2, dtype=np.float32)
    sentences = [
        {"text": "hi", "start_ms": 0, "end_ms": 50},          # too short: even path
        {"text": "   ", "start_ms": 0, "end_ms": 1000},       # whitespace-only: skipped
        {"text": "hello world", "start_ms": 100, "end_ms": 1900},
    ]
    prepared = _prepare_segments(waveform, sentences, 16000)
    assert [entry[0] for entry in prepared] == [["hi"], ["hello", "world"]]

    short_words, _seg, start, end, even = prepared[0]
    assert even is not None
    assert [row["word"] for row in even] == short_words
    assert_rows_bounded(even, start, end)

    # Long sentence goes to the aligner, short one does not.
    fake = _RecordingAligner()
    import ttml_fixer.services.aligner as aligner_mod
    original = aligner_mod.get_aligner
    aligner_mod.get_aligner = lambda model_id=None: fake
    try:
        out = _align_segments(waveform, sentences, 16000, prepared=prepared)
    finally:
        aligner_mod.get_aligner = original
    assert fake.calls == [1]
    assert [row["word"] for row in out] == ["hi", "HELLO", "WORLD"]
    assert_rows_bounded([out[0]], 0, 50)
    assert_rows_bounded(out[1:], 100, 1900)


def test_reversed_sentence_window_must_not_emit_reversed_or_out_of_window_spans():
    window = {"text": "alpha beta", "start_ms": 5000, "end_ms": 1000}
    lo, hi = 1000, 5000
    waveform = np.zeros(16000 * 2, dtype=np.float32)

    # Path 1: short/reversed windows take the even-distribution path.
    prepared = _prepare_segments(waveform, [window], 16000)
    even_rows = prepared[0][4]
    assert even_rows is not None
    for row in even_rows:
        assert lo <= row["start_ms"] <= row["end_ms"] <= hi, row
        # Corrected windows interpolate non-acoustically and say so.
        assert row["synthetic"] is True
        assert row["provenance"]["window_corrected"] is True

    # Path 2: the aligned path clamps against the same reversed window.
    fake = _RecordingAligner()
    import ttml_fixer.services.aligner as aligner_mod
    original = aligner_mod.get_aligner
    aligner_mod.get_aligner = lambda model_id=None: fake
    try:
        out = _align_segments(
            None, [window], 16000,
            prepared=[(window["text"].split(), "SEG", 5000, 1000, None)],
        )
    finally:
        aligner_mod.get_aligner = original
    for row in out:
        assert lo <= row["start_ms"] <= row["end_ms"] <= hi, row
        # The window correction is recorded on every row of that window.
        assert row["was_clamped"] is True
        assert row["provenance"]["window_corrected"] is True


def test_non_finite_sentence_windows_are_rejected_explicitly():
    from ttml_fixer.services.pipeline import _normalise_sentence_window

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _normalise_sentence_window(bad, 1000)
        with pytest.raises(ValueError):
            _normalise_sentence_window(1000, bad)
    # Reversed finite windows normalise into their own span, with a flag.
    assert _normalise_sentence_window(5000, 1000) == (1000, 5000, True)
    assert _normalise_sentence_window(1000, 5000) == (1000, 5000, False)


def test_even_in_window_rows_are_labelled_non_acoustic():
    rows = pipeline._even_in_window(["alpha", "beta"], 5000, 1000)
    assert [row["word"] for row in rows] == ["alpha", "beta"]
    for row in rows:
        assert row["synthetic"] is True
        assert row["non_acoustic"] is True
        assert row["token_state"] == TokenState.UNCERTAIN.value
        assert row["provenance"]["window_corrected"] is True
        assert row["provenance"]["non_acoustic"] is True
        assert 1000 <= row["start_ms"] <= row["end_ms"] <= 5000


def test_evenly_distribute_rows_are_labelled_non_acoustic():
    rows = evenly_distribute(["a", "b", "c"], 900)
    assert [row["word"] for row in rows] == ["a", "b", "c"]
    for row in rows:
        assert row["synthetic"] is True
        assert row["non_acoustic"] is True
        assert row["is_sung"] is None
        assert row["token_state"] == TokenState.UNCERTAIN.value
        assert row["provenance"]["timing_source"] == "even_spacing_fallback"
        assert row["uncertainty_ms"] > 0


def test_sentence_clamp_records_boundary_corrections():
    sentences = [{"text": "alpha beta", "start_ms": 1000, "end_ms": 4000}]
    prepared = [(["alpha", "beta"], "SEG", 1000, 4000, None)]
    fake = _RecordingAligner(overshoot_ms=400)
    import ttml_fixer.services.aligner as aligner_mod
    original = aligner_mod.get_aligner
    aligner_mod.get_aligner = lambda model_id=None: fake
    try:
        out = _align_segments(None, sentences, 16000, prepared=prepared)
    finally:
        aligner_mod.get_aligner = original
    # Clamped rows record the correction; unclamped rows keep their evidence
    # byte-for-byte (acoustic ends stay separate from presentation clamps).
    assert out[0]["was_clamped"] is True
    assert out[0]["provenance"]["boundary_correction"]["kinds"] == ["window_clamp"]
    assert "provenance" not in out[1]
    assert out[1]["start_ms"] == 1300 and out[1]["end_ms"] == 1950
