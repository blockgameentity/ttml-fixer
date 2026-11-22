"""R1.5 generated lyric/token property tests: order, merged/split tokens,
contractions, sentence-edge cases, empty/whitespace tokens, and metadata
retention.

All sequences come from deterministic seeded generators. Nothing touches the
network or model weights and this file never imports torch (waveform-shaped
values are plain sentinels/numpy arrays; the helpers under test are
duck-typed).

Metadata retention (ROADMAP §3 "models/, sentence offsetting"):

* FIXED HERE: ``WordTiming`` used to drop unmodelled uncertainty/provenance
  keys (``extra="ignore"``). It now retains them (``extra="allow"``); the
  regression test is ``test_word_timing_retains_unmodelled_evidence_fields``.
  Schema change is additive/backward compatible (no version bump); pinned by
  ``test_word_timing_schema_is_backward_compatible``.
* FIXED (R6.4, was xfail strict=True): the sentence-offsetting path in
  ``pipeline._align_sentence_segments`` used to rebuild only word/start/end
  dicts and drop aligner evidence; it now retains every evidence key and
  records boundary corrections (``test_sentence_offsetting_...``).
* FIXED (R6.2, was xfail strict=True): audio-only ASR failure used to align
  the placeholder error message as if it were song lyrics; it now fails
  explicitly with a typed error and the placeholder is never aligned or
  rendered (``test_audio_only_asr_failure_...``).
* MAPPING EVIDENCE: R6.1's explicit model/subword-to-display-token mapping
  labels round-trip through ``WordTiming``/``ProcessingResult``.
"""

from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace
from typing import Any, cast

import pytest

from ttml_fixer.models import (
    ProcessingResult,
    ProcessingStatus,
    TokenState,
    WordTiming,
)
from ttml_fixer.services import pipeline
from ttml_fixer.services.aligner import Aligner
from ttml_fixer.services.lyric_check import reconcile, redistribute
from ttml_fixer.services.lyric_lattice import (
    alignment_words_for_plan,
    build_alignment_plan,
    build_lattice,
    collapse_alignment_timings,
)

SEEDS = [0, 1, 2, 3, 5, 8, 13, 21]

# Duck-typed helper alias: this test passes a plain sentinel as the waveform
# and never imports torch (see module docstring).
_align_segments = cast(Any, pipeline._align_sentence_segments)

#: Display tokens covering contractions, initialisms, shorthand, digits,
#: repeated tokens, Unicode and punctuation that must survive verbatim.
DISPLAY_POOL = [
    "I'm", "don't", "can't", "U.S.A.", "IDK", "tbh", "5", "la", "la", "la",
    "文", "café", "word.", "<tag>", "naïve", "i’ma",
]

ASR_MERGE_PAIRS = [("one", "two", "onetwo"), ("la", "la", "lala")]


def gen_display(rng: random.Random, count: int) -> list[str]:
    return [rng.choice(DISPLAY_POOL) for _ in range(count)]


def fixture_timings(words: list[str], *, metadata: bool = False) -> list[dict]:
    rows = []
    for i, word in enumerate(words):
        row = {"word": word, "start_ms": i * 100, "end_ms": i * 100 + 80}
        if metadata and i == 0:
            row.update({
                "confidence": 0.25,
                "uncertainty_ms": 55.0,
                "source_experts": ["qwen"],
                "provenance": {"extractor": "fixture_v1"},
            })
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Lattice: display order, merged/split tokens, contractions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_lattice_preserves_generated_display_tokens_verbatim_and_in_order(seed):
    rng = random.Random(seed)
    for _case in range(20):
        displays = gen_display(rng, rng.randint(1, 12))
        tokens = build_lattice(" ".join(displays))
        assert [token.display for token in tokens] == displays


@pytest.mark.parametrize("seed", SEEDS)
def test_alignment_plan_expands_and_collapse_merges_split_tokens_in_order(seed):
    """Merged/split token property: display tokens may expand to several
    pronunciation words for the aligner; collapsing must return exactly the
    display tokens, in order, with spans covering their sub-timings."""
    rng = random.Random(seed)
    for _case in range(15):
        displays = gen_display(rng, rng.randint(1, 8))
        tokens = build_lattice(" ".join(displays))
        plan = build_alignment_plan(tokens, prefer_expansions=True)
        spoken = alignment_words_for_plan(plan)
        assert len(spoken) >= len(plan)
        rows = fixture_timings(spoken)
        out = collapse_alignment_timings(rows, plan)

        assert [row["word"] for row in out] == displays
        cursor = 0
        for item, row in zip(plan, out, strict=True):
            count = len(item.path.tokens or (item.path.text,))
            sub = rows[cursor:cursor + count]
            cursor += count
            assert row["start_ms"] == min(s["start_ms"] for s in sub)
            assert row["end_ms"] == max(s["end_ms"] for s in sub)
            assert row["pronunciation_path"] == item.path.text
            assert row["pronunciation_kind"] == item.path.kind
        for a, b in zip(out, out[1:], strict=False):
            assert a["end_ms"] <= b["start_ms"]


def test_collapse_merges_repeated_contractions_without_rewriting_display():
    tokens = build_lattice("don't don't U.S.A. I'm")
    plan = build_alignment_plan(tokens, prefer_expansions=True)
    spoken = alignment_words_for_plan(plan)
    # Contractions and initialisms split into pronunciation words.
    assert spoken == ["do", "not", "do", "not", "U", "S", "A", "i", "am"]
    rows = fixture_timings(spoken)
    out = collapse_alignment_timings(rows, plan)
    assert [row["word"] for row in out] == ["don't", "don't", "U.S.A.", "I'm"]
    # Repeated display tokens keep independent spans (positional identity).
    assert out[0]["start_ms"] == 0 and out[1]["start_ms"] == 200
    assert out[0] is not out[1]


def test_collapse_retains_first_subtoken_evidence_on_merged_rows():
    """Characterization: merged rows keep the *first* sub-timing's evidence.

    Evidence carried by later sub-timings (rows[1:]) is currently dropped by
    the ``dict(rows[0])`` merge. That gap is exposed here and reported as a
    limitation; ROADMAP R6.1 ("explicit model/subword-to-display-token
    mapping") is the designated repair, so this test pins only the part that
    genuinely survives today.
    """
    tokens = build_lattice("I'm")
    plan = build_alignment_plan(tokens, prefer_expansions=True)
    rows = fixture_timings(["i", "am"], metadata=True)
    rows[1]["confidence"] = 0.75
    rows[1]["second_row_evidence"] = "lost-today"
    out = collapse_alignment_timings(rows, plan)
    assert len(out) == 1
    assert out[0]["confidence"] == 0.25
    assert out[0]["provenance"] == {"extractor": "fixture_v1"}
    assert out[0]["source_experts"] == ["qwen"]


def test_collapse_returns_timings_unchanged_on_count_mismatch():
    """Characterization of the conservative contract: on a count mismatch the
    helper returns the input rows untouched rather than fabricating display
    rows. Callers must detect the mismatch (R6.1 will replace this with an
    explicit mapping)."""
    tokens = build_lattice("I'm IDK")
    plan = build_alignment_plan(tokens, prefer_expansions=True)
    rows = fixture_timings(["i", "am", "eye"])  # one short of "i am eye dee kay"
    out = collapse_alignment_timings(rows, plan)
    assert out is rows


# ---------------------------------------------------------------------------
# lyric_check.reconcile: repeats, contractions, empty/whitespace tokens
# ---------------------------------------------------------------------------


def test_reconcile_keeps_repeated_token_positions_and_run_evidence():
    words = ["la", "la", "la", "x", "y", "z", "w", "la", "la", "la"]
    rec = reconcile(words, "la la la la la la")
    assert rec.words == words
    assert rec.unsung_runs == [(3, 7)]
    assert [rec.token_states[i] for i in (3, 4, 5, 6)] == ["unsung"] * 4
    assert rec.token_states[0] == TokenState.SUNG.value
    assert rec.token_states[8] == TokenState.SUNG.value


@pytest.mark.parametrize("seed", SEEDS)
def test_reconcile_invariants_hold_for_generated_sequences(seed):
    rng = random.Random(seed)
    for _case in range(15):
        words = gen_display(rng, rng.randint(1, 14))
        # Transcript: the words minus a 4-word window, so a real unsung run
        # appears somewhere, plus one extra ASR hallucination.
        cut = rng.randint(0, max(0, len(words) - 4))
        heard = words[:cut] + words[cut + 4:] + ["hallucinated"]
        rec = reconcile(words, " ".join(heard))

        assert rec.words == words  # never rewritten or reordered
        assert len(rec.supported) == len(rec.provenance) == len(words)
        cursor = 0
        for start, end in rec.unsung_runs:
            assert 0 <= start < end <= len(words)
            assert start >= cursor  # runs are ordered and disjoint
            assert end - start >= 4  # below MIN_RUN runs are rescued
            cursor = end
        for i, supported in enumerate(rec.supported):
            in_run = any(start <= i < end for start, end in rec.unsung_runs)
            assert supported != in_run
        for start, end in rec.unsung_runs:
            assert all(rec.provenance[i] == "unsung_run" for i in range(start, end))


def test_reconcile_matches_contractions_accents_and_curly_apostrophes():
    # Curly apostrophe vs. ASCII apostrophe: comparison-only normalization.
    rec = reconcile(["don't", "you"], "don’t you")
    assert rec.supported == [True, True]
    assert rec.words == ["don't", "you"]  # display is never rewritten

    rec = reconcile(["Café!", "naïve"], "cafe naive")
    assert rec.supported == [True, True]
    assert rec.words == ["Café!", "naïve"]

    # A contraction and its expansion are also near matches via the lattice.
    tokens = build_lattice("don't")
    plan = build_alignment_plan(tokens, prefer_expansions=True)
    assert alignment_words_for_plan(plan) == ["do", "not"]


def test_empty_and_whitespace_tokens_stay_stable_everywhere():
    # _reconcile keeps empty/whitespace display tokens positionally verbatim.
    words = ["la", "", "  ", "la"]
    rows = fixture_timings(words)
    out = Aligner._reconcile(rows, words, 400)
    assert [row["word"] for row in out] == words

    # The lattice tokenizer never fabricates empty display tokens from runs
    # of whitespace.
    assert [t.display for t in build_lattice("a   b\n\t c")] == ["a", "b", "c"]

    # Empty inputs stay empty instead of erroring.
    assert reconcile([], "some transcript").words == []
    rec = reconcile([""], "")
    assert rec.supported == [True]
    assert rec.provenance == ["unchecked"]

    # An empty token between real words is kept, not dropped.
    rec = reconcile(["a", "", "b"], "a b")
    assert rec.words == ["a", "", "b"]
    assert len(rec.supported) == 3


def test_redistribute_keeps_repeated_tokens_and_unsung_markers():
    words = ["la", "x", "y", "z", "w", "la"]
    rec = reconcile(words, "la la")
    assert rec.unsung_runs == [(1, 5)]
    timings = fixture_timings(["la", "la"])
    out = redistribute(timings, rec)
    assert [row["word"] for row in out] == words
    assert out[0]["word"] == "la" and out[-1]["word"] == "la"
    for row in out[1:5]:
        assert row["unsung"] is True
        assert row["is_sung"] is False
        assert row["token_state"] == TokenState.UNSUNG.value


# ---------------------------------------------------------------------------
# Metadata retention: WordTiming (FIXED here) and sentence offsetting (R6)
# ---------------------------------------------------------------------------

EVIDENCE_FIELDS = {
    "confidence": 0.42,
    "uncertainty_ms": 80.0,
    "source_experts": ["qwen", "ctc"],
    "was_snapped": True,
    "was_clamped": True,
    "is_sung": False,
    "token_state": TokenState.UNCERTAIN.value,
    "vocal_layer": "backing",
    "provider_provenance": "fixture",
    "pronunciation_path": "eye dee kay",
    "pronunciation_kind": "shorthand_expansion",
    "pronunciation_tokens": ["eye", "dee", "kay"],
}

#: Keys that exist on aligner/reconciliation rows but not on the WordTiming
#: schema. Previously dropped by ``extra="ignore"``; the fix retains them.
UNMODELLED_EVIDENCE = {
    "provenance": {"extractor": "fixture_v1", "anchor_id": "anchor_3"},
    "unsung": True,
    "source_line_index": 7,
    "source_line_text": "custom source line",
    "custom_future_field": {"nested": ["kept"]},
}


def test_word_timing_retains_unmodelled_uncertainty_and_provenance_fields():
    """Regression test for the R1.5 contained fix (models/): WordTiming must
    retain uncertainty/provenance keys it does not model, through construction,
    ``model_dump``, and ProcessingResult (cache hydration) round trips."""
    row = {
        "word": "IDK",
        "start_ms": 0,
        "end_ms": 200,
        **EVIDENCE_FIELDS,
        **UNMODELLED_EVIDENCE,
    }
    word = WordTiming(**row)
    dumped = word.model_dump()
    for key, value in UNMODELLED_EVIDENCE.items():
        assert dumped[key] == value, key
    for key, value in EVIDENCE_FIELDS.items():
        assert dumped[key] == value, key

    # Through the result model (API serialization and cache hydration path).
    result = ProcessingResult(id="job", status=ProcessingStatus.COMPLETED, words=[word])
    payload = result.model_dump(mode="json")
    assert payload["words"][0]["provenance"] == UNMODELLED_EVIDENCE["provenance"]
    assert payload["words"][0]["unsung"] is True
    assert payload["words"][0]["custom_future_field"] == {"nested": ["kept"]}
    rehydrated = ProcessingResult.model_validate(payload)
    assert rehydrated.words[0].model_dump()["provenance"] == UNMODELLED_EVIDENCE["provenance"]
    assert rehydrated.words[0].model_dump()["custom_future_field"] == {"nested": ["kept"]}


def test_word_timing_schema_is_backward_compatible():
    """Schema-compat pin: the retention fix is additive (no version bump).

    Old payloads containing only known fields validate and serialize exactly
    as before; no known field was renamed, removed, or retyped.
    """
    known_fields = {
        "word", "start_ms", "end_ms", "confidence", "uncertainty_ms",
        "source_experts", "was_snapped", "was_clamped", "is_sung",
        "token_state", "vocalist_or_layer", "vocal_layer",
        "provider_provenance", "pronunciation_path", "pronunciation_kind",
        "pronunciation_tokens",
    }
    old_payload = {"word": "hello", "start_ms": 0, "end_ms": 500}
    word = WordTiming(**old_payload)
    dumped = word.model_dump()
    assert set(dumped) == known_fields
    assert dumped["word"] == "hello"
    assert dumped["start_ms"] == 0 and dumped["end_ms"] == 500
    assert dumped["token_state"] == TokenState.SUNG.value
    assert dumped["source_experts"] == []
    assert dumped["vocal_layer"] is dumped["vocalist_or_layer"] is None

    # An old-style cached document still hydrates without error.
    cached = {
        "id": "cached",
        "status": "completed",
        "ttml_content": "<ttml />",
        "words": [old_payload],
    }
    result = ProcessingResult.model_validate(cached)
    assert result.words[0].word == "hello"


def test_sentence_offsetting_retains_aligner_uncertainty_and_provenance_fields():
    rich_rows = [
        {
            "word": "alpha",
            "start_ms": 10,
            "end_ms": 300,
            "confidence": 0.9,
            "uncertainty_ms": 12.0,
            "source_experts": ["qwen"],
            "was_clamped": True,
            "provenance": {"extractor": "fixture_v1"},
        },
        {
            "word": "beta",
            "start_ms": 300,
            "end_ms": 590,
            "confidence": 0.8,
            "uncertainty_ms": 20.0,
            "source_experts": ["ctc"],
            "provenance": {"extractor": "fixture_v1"},
        },
    ]

    class _FakeAligner:
        def align_batch(self, segments, sample_rate=16000):
            del segments, sample_rate
            return [rich_rows]

    import ttml_fixer.services.aligner as aligner_mod
    original = aligner_mod.get_aligner
    aligner_mod.get_aligner = lambda model_id=None: _FakeAligner()
    try:
        out = _align_segments(
            None,
            [{"text": "alpha beta", "start_ms": 1000, "end_ms": 4000}],
            16000,
            prepared=[(["alpha", "beta"], "SEG", 1000, 4000, None)],
        )
    finally:
        aligner_mod.get_aligner = original

    for src, row in zip(rich_rows, out, strict=True):
        retained = set(src) - {"word", "start_ms", "end_ms"}
        assert retained <= set(row), f"lost evidence keys: {sorted(retained - set(row))}"
    assert out[0]["uncertainty_ms"] == 12.0
    assert out[0]["provenance"] == {"extractor": "fixture_v1"}
    # Evidence round trip: the offset/clamp path keeps values byte-for-byte.
    assert out[0]["confidence"] == 0.9
    assert out[1]["source_experts"] == ["ctc"]
    # No correction applied: no keys added or removed, byte-for-byte.
    assert set(out[0]) == set(rich_rows[0])
    assert set(out[1]) == set(rich_rows[1])


def test_sentence_clamp_records_corrections_without_dropping_evidence():
    """Clamped rows keep their evidence AND gain a recorded boundary
    correction (R6.6): acoustic ends, presentation clamps and playback
    compensation stay separate concerns."""
    rich_rows = [
        {
            "word": "alpha",
            "start_ms": -400,
            "end_ms": 300,
            "confidence": 0.9,
            "uncertainty_ms": 12.0,
            "source_experts": ["qwen"],
            "provenance": {"extractor": "fixture_v1"},
        },
    ]

    class _FakeAligner:
        def align_batch(self, segments, sample_rate=16000):
            del segments, sample_rate
            return [rich_rows]

    import ttml_fixer.services.aligner as aligner_mod
    original = aligner_mod.get_aligner
    aligner_mod.get_aligner = lambda model_id=None: _FakeAligner()
    try:
        out = _align_segments(
            None,
            [{"text": "alpha", "start_ms": 1000, "end_ms": 4000}],
            16000,
            prepared=[(["alpha"], "SEG", 1000, 4000, None)],
        )
    finally:
        aligner_mod.get_aligner = original

    row = out[0]
    assert row["start_ms"] == 1000  # clamped into the window
    assert row["was_clamped"] is True
    assert row["provenance"]["boundary_correction"]["kinds"] == ["window_clamp"]
    assert row["provenance"]["extractor"] == "fixture_v1"  # evidence kept
    assert row["confidence"] == 0.9
    assert row["uncertainty_ms"] == 12.0


def test_audio_only_asr_failure_never_presents_placeholder_as_lyrics(monkeypatch):
    from ttml_fixer.services import aligner as aligner_mod
    from ttml_fixer.services import transcriber as transcriber_mod

    placeholder = "[Transcription unavailable - please provide lyrics]"

    class _RecordingAligner:
        def __init__(self):
            self.seen: list[str] = []

        def align(self, waveform, text, sample_rate=16000, language=None, **kwargs):
            del waveform, sample_rate, language, kwargs
            self.seen.append(text)
            return [
                {"word": word, "start_ms": i * 300, "end_ms": i * 300 + 250}
                for i, word in enumerate(text.split())
            ]

    fake = _RecordingAligner()

    def broken_transcriber():
        raise RuntimeError("no weights available offline")

    monkeypatch.setattr(pipeline, "load_audio", lambda _bytes, _sr: object())
    monkeypatch.setattr(pipeline, "get_audio_duration", lambda _w, _sr: 3.0)
    monkeypatch.setattr(transcriber_mod, "get_transcriber", broken_transcriber)
    monkeypatch.setattr(aligner_mod, "get_aligner", lambda model_id=None: fake)

    result = asyncio.run(pipeline.process_audio(b"RIFF-fake-audio"))

    placeholder_tokens = set(placeholder.split())
    assert all(text != placeholder for text in fake.seen), (
        f"placeholder aligned as lyrics: {fake.seen}"
    )
    assert not any(word.word in placeholder_tokens for word in result.words), (
        f"placeholder tokens presented as lyrics: {[w.word for w in result.words]}"
    )
    # R6.2: the failure is explicit, not a degraded lyric render.
    assert result.status == ProcessingStatus.FAILED
    assert result.error
    assert placeholder not in (result.ttml_content or "")
    assert placeholder not in (result.error or "")
    assert not result.words


@pytest.mark.parametrize("exc_type", [RuntimeError, ValueError, OSError])
def test_audio_only_asr_exceptions_fail_explicitly_for_any_error_type(
    monkeypatch, exc_type
):
    from ttml_fixer.services import aligner as aligner_mod
    from ttml_fixer.services import transcriber as transcriber_mod

    class _RecordingAligner:
        def __init__(self):
            self.seen: list[str] = []

        def align(self, waveform, text, sample_rate=16000, language=None, **kwargs):
            del waveform, sample_rate, language, kwargs
            self.seen.append(text)
            return [
                {"word": word, "start_ms": i * 300, "end_ms": i * 300 + 250}
                for i, word in enumerate(text.split())
            ]

    fake = _RecordingAligner()

    def broken_transcriber():
        raise exc_type("ASR stage failed")

    monkeypatch.setattr(pipeline, "load_audio", lambda _bytes, _sr: object())
    monkeypatch.setattr(pipeline, "get_audio_duration", lambda _w, _sr: 3.0)
    monkeypatch.setattr(transcriber_mod, "get_transcriber", broken_transcriber)
    monkeypatch.setattr(aligner_mod, "get_aligner", lambda model_id=None: fake)

    result = asyncio.run(pipeline.process_audio(b"RIFF-fake-audio"))
    assert result.status == ProcessingStatus.FAILED
    assert result.error
    assert not result.words
    assert not fake.seen, "aligner must not run when audio-only ASR failed"


def test_audio_only_empty_transcript_fails_explicitly(monkeypatch):
    """R6.2: an acoustic result with no lyric content is irrecoverable; it
    fails explicitly instead of rendering an empty/aligned placeholder."""
    from types import SimpleNamespace

    from ttml_fixer.services import aligner as aligner_mod
    from ttml_fixer.services import transcriber as transcriber_mod

    class _RecordingAligner:
        def __init__(self):
            self.seen: list[str] = []

        def align(self, waveform, text, sample_rate=16000, language=None, **kwargs):
            del waveform, sample_rate, language, kwargs
            self.seen.append(text)
            return [
                {"word": word, "start_ms": i * 300, "end_ms": i * 300 + 250}
                for i, word in enumerate(text.split())
            ]

    fake = _RecordingAligner()

    class _EmptyTranscriber:
        def transcribe_result(self, waveform, sample_rate=16000):
            del waveform, sample_rate
            return SimpleNamespace(text="   ", language=None)

    monkeypatch.setattr(pipeline, "load_audio", lambda _bytes, _sr: object())
    monkeypatch.setattr(pipeline, "get_audio_duration", lambda _w, _sr: 3.0)
    monkeypatch.setattr(
        transcriber_mod, "get_transcriber", lambda: _EmptyTranscriber()
    )
    monkeypatch.setattr(aligner_mod, "get_aligner", lambda model_id=None: fake)

    result = asyncio.run(pipeline.process_audio(b"RIFF-fake-audio"))
    assert result.status == ProcessingStatus.FAILED
    assert result.error
    assert not result.words
    assert not fake.seen


def test_mapping_evidence_round_trips_through_word_timing_and_result():
    """R6.1/R6.4: token-mapping labels and non-acoustic markers survive the
    API model and cache-hydration round trip."""
    rows = Aligner._reconcile(
        [{"word": "onetwo", "start_ms": 100, "end_ms": 400}],
        ["one", "two", "three"],
        1000,
    )
    words = [WordTiming(**row) for row in rows]
    result = ProcessingResult(
        id="job", status=ProcessingStatus.COMPLETED, words=words
    )
    payload = result.model_dump(mode="json")
    rehydrated = ProcessingResult.model_validate(payload)
    for src, word in zip(rows, rehydrated.words, strict=True):
        dumped = word.model_dump()
        assert dumped["token_mapping"] == src["token_mapping"]
        assert dumped["synthetic"] is True
        assert dumped["non_acoustic"] is True
        assert dumped["token_state"] == TokenState.UNCERTAIN.value
        assert dumped["provenance"] == src["provenance"]


def test_degraded_and_mock_output_is_marked_non_acoustic(monkeypatch):
    """R6.4: mock/degraded output is explicitly non-acoustic at row, provenance
    and result level so R5 can refuse to cache it as trusted."""
    from ttml_fixer.services import aligner as aligner_mod
    from ttml_fixer.services import transcriber as transcriber_mod
    from ttml_fixer.services.aligner import evenly_distribute

    class _MockTranscriber:
        def transcribe_result(self, waveform, sample_rate=16000):
            del waveform, sample_rate
            return SimpleNamespace(
                text="[Mock transcription - enable real models]",
                language=None,
            )

    class _MockAligner:
        def align(self, waveform, text, sample_rate=16000, language=None, **kwargs):
            del waveform, sample_rate, language, kwargs
            return evenly_distribute(text.split(), 3000)

    monkeypatch.setattr(pipeline, "load_audio", lambda _bytes, _sr: object())
    monkeypatch.setattr(pipeline, "get_audio_duration", lambda _w, _sr: 3.0)
    monkeypatch.setattr(
        transcriber_mod, "get_transcriber", lambda: _MockTranscriber()
    )
    monkeypatch.setattr(
        aligner_mod, "get_aligner", lambda model_id=None: _MockAligner()
    )

    result = asyncio.run(pipeline.process_audio(b"RIFF-fake-audio"))
    assert result.status == ProcessingStatus.COMPLETED
    assert result.provenance["non_acoustic_output"] is True
    assert result.provenance["acoustic_timing_evidence"] == "synthetic"
    assert "synthetic_timings" in result.degraded
    assert result.confidence["synthetic_words"] == len(result.words)
    assert result.confidence["confidence_provenance"] == "heuristic_labels"
