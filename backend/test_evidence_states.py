"""R6 evidence regression tests: verification states, model-layer marking,
MMS pronunciation abstention, and frozen calibration/formatter identity.

Roadmap coverage:

* R6.3 (lyric_check): unchecked verification is distinct from verified
  agreement; ASR omission marks tokens ``disputed`` — never proof of unsung;
  disputed tokens are preserved and labelled, never dropped. The explicit
  states survive into ``models`` output.
* R6.4 (models): evidence fields are typed, additive and serialized only when
  asserted (pre-v2 payloads dump byte-identically); mock/interpolated output
  is marked non-acoustic/degraded in the model layer for R5 trusted-cache
  rules; the model layer claims single-layer rendering only (no duet).
* R6.5 (transcriber/ctc_aligner/calibration): the detected language is
  retained from the single reconcile ASR pass; MMS_FA abstains explicitly for
  unsupported scripts — never a fake ``"a"`` pronunciation scored and claimed
  as verified pronunciation evidence; calibration treats abstention as no
  evidence instead of a fabricated zero score.
* R6.7-part: calibration fitted state is frozen/versioned; formatter
  adaptation is frozen by default and versioned.

Deterministic and offline: everything is generated locally. The pure-logic
tests request the ``offline`` guard; the transcriber/CTC tests inject
controlled fake model outputs (no weights, no network).
"""

from __future__ import annotations

import pytest

from ttml_fixer.models import (
    SCHEMA_VERSION,
    ProcessingResult,
    ProcessingStatus,
    TokenState,
    VerificationState,
    WordTiming,
    verification_summary,
)
from ttml_fixer.services.calibration import (
    CALIBRATION_STATE_VERSION,
    BoundaryCalibrator,
    annotate_timings,
    boundary_features,
)
from ttml_fixer.services.lyric_check import (
    Reconciliation,
    reconcile,
    redistribute,
    verification_state_for,
)

#: The 16 pre-v2 WordTiming keys. New evidence fields must not appear on old
#: payloads (additive-only schema evolution, pinned for my change).
LEGACY_WORD_KEYS = {
    "word", "start_ms", "end_ms", "confidence", "uncertainty_ms",
    "source_experts", "was_snapped", "was_clamped", "is_sung",
    "token_state", "vocalist_or_layer", "vocal_layer",
    "provider_provenance", "pronunciation_path", "pronunciation_kind",
    "pronunciation_tokens",
}


def fixture_timings(words: list[str]) -> list[dict]:
    return [
        {"word": word, "start_ms": i * 300, "end_ms": i * 300 + 250}
        for i, word in enumerate(words)
    ]


# ---------------------------------------------------------------------------
# R6.3: unchecked vs verified agreement vs disputed (ASR omission is not proof)
# ---------------------------------------------------------------------------


def test_unchecked_verification_is_distinct_from_verified_agreement(offline):
    rec = reconcile(["alpha", "beta"], "")
    # Verification never ran: words are preserved and never claimed verified.
    assert rec.words == ["alpha", "beta"]
    assert rec.supported == [True, True]
    assert rec.provenance == ["unchecked", "unchecked"]
    assert rec.verification_states == ["unchecked", "unchecked"]
    assert "verified_agreement" not in rec.verification_states

    out = redistribute(fixture_timings(rec.supported_words), rec)
    assert [row["verification_state"] for row in out] == ["unchecked", "unchecked"]
    word = WordTiming(**out[0])
    assert word.verification_state == "unchecked"


def test_verified_agreement_requires_explicit_transcript_match(offline):
    rec = reconcile(["la", "la"], "la la")
    assert rec.verification_states == ["verified_agreement", "verified_agreement"]
    out = redistribute(fixture_timings(["la", "la"]), rec)
    assert all(row["token_state"] == TokenState.SUNG.value for row in out)
    assert all(row["verification_state"] == "verified_agreement" for row in out)


def test_near_match_is_probable_agreement_not_sung(offline):
    rec = Reconciliation(["héllo"], [True], [], ["near_transcript_match"])
    assert rec.verification_states == ["probable_agreement"]
    out = redistribute([{"word": "héllo", "start_ms": 0, "end_ms": 250}], rec)
    # Regression pin: near matches were mislabelled "sung" (endswith bug)
    # while Reconciliation.token_states said "uncertain".
    assert out[0]["token_state"] == TokenState.UNCERTAIN.value
    assert out[0]["verification_state"] == "probable_agreement"


def test_asr_omission_marks_disputed_and_never_drops_tokens(offline):
    words = ["la", "x", "y", "z", "w", "la"]
    rec = reconcile(words, "la la")
    assert rec.unsung_runs == [(1, 5)]
    # Omission is not proof: the run is disputed, not "verified unsung".
    assert rec.verification_states[0] == "verified_agreement"
    assert rec.verification_states[1:5] == ["disputed"] * 4
    assert "verified_agreement" not in rec.verification_states[1:5]

    out = redistribute(fixture_timings(["la", "la"]), rec)
    # Every token is preserved, in order, with its uncertainty labelled.
    assert [row["word"] for row in out] == words
    for row in out[1:5]:
        assert row["verification_state"] == "disputed"
        assert row["token_state"] == TokenState.UNSUNG.value
        assert row["uncertainty_ms"] == 200.0


def test_short_rescued_runs_are_disputed_and_uncertain(offline):
    words = ["a", "x", "y", "b"]
    rec = reconcile(words, "a b")
    assert rec.unsung_runs == []  # short runs are rescued, not deleted
    assert rec.provenance[1] == "short_uncertain_run"
    assert rec.verification_states[1] == "disputed"
    # After rescue all four words are supported, so redistribution receives
    # one timing per word and the rescued ones stay disputed and uncertain.
    out = redistribute(fixture_timings(rec.supported_words), rec)
    assert [row["word"] for row in out] == words
    assert out[1]["token_state"] == TokenState.UNCERTAIN.value
    assert out[1]["verification_state"] == "disputed"


def test_verification_state_survives_into_models_output(offline):
    words = ["la", "x", "y", "z", "w", "la"]
    rec = reconcile(words, "la la")
    out = redistribute(fixture_timings(["la", "la"]), rec)
    model_words = [WordTiming(**row) for row in out]
    result = ProcessingResult(
        id="job", status=ProcessingStatus.COMPLETED, words=model_words
    )
    payload = result.model_dump(mode="json")
    assert [w["verification_state"] for w in payload["words"]] == (
        ["verified_agreement", "disputed", "disputed", "disputed", "disputed",
         "verified_agreement"]
    )
    # The result-level summary is derived and survives hydration.
    assert payload["verification"] == {
        "unchecked": 0,
        "verified_agreement": 2,
        "probable_agreement": 0,
        "disputed": 4,
        "not_asserted": 0,
        "total": 6,
    }
    assert payload["schema_version"] == SCHEMA_VERSION
    rehydrated = ProcessingResult.model_validate(payload)
    assert rehydrated.words[1].verification_state == "disputed"
    assert rehydrated.verification == payload["verification"]


def test_word_timing_rejects_unknown_verification_state(offline):
    with pytest.raises(ValueError, match="unknown verification state"):
        WordTiming(word="x", start_ms=0, end_ms=1, verification_state="verified")


def test_verification_state_for_is_conservative_for_unknown_provenance(offline):
    assert verification_state_for(True, "unchecked") == "unchecked"
    assert verification_state_for(True, "exact_transcript_match") == "verified_agreement"
    assert verification_state_for(True, "near_transcript_match") == "probable_agreement"
    assert verification_state_for(False, "unsung_run") == "disputed"
    assert verification_state_for(True, "short_uncertain_run") == "disputed"
    assert verification_state_for(True, "something_new") == "probable_agreement"
    assert verification_state_for(False, "something_new") == "disputed"


# ---------------------------------------------------------------------------
# R6.4: typed evidence fields, mock/interpolated marking, single-layer truth
# ---------------------------------------------------------------------------


def test_word_timing_serializes_new_evidence_fields_only_when_asserted(offline):
    old_payload = {"word": "hello", "start_ms": 0, "end_ms": 500}
    word = WordTiming(**old_payload)
    # Pre-v2 payloads dump with exactly the legacy keys (additive-only).
    assert set(word.model_dump()) == LEGACY_WORD_KEYS

    rich = WordTiming(
        word="x",
        start_ms=0,
        end_ms=1,
        verification_state=VerificationState.DISPUTED.value,
        synthetic=True,
        non_acoustic=True,
    )
    dumped = rich.model_dump()
    assert dumped["verification_state"] == "disputed"
    assert dumped["synthetic"] is True and dumped["non_acoustic"] is True

    # Evidence survives ProcessingResult serialization and cache hydration.
    result = ProcessingResult(id="j", status=ProcessingStatus.COMPLETED, words=[rich])
    payload = result.model_dump(mode="json")
    assert payload["words"][0]["synthetic"] is True
    rehydrated = ProcessingResult.model_validate(payload)
    assert rehydrated.words[0].non_acoustic is True
    assert rehydrated.words[0].verification_state == "disputed"


def test_processing_result_is_single_layer_and_never_claims_duet(offline):
    result = ProcessingResult(id="j", status=ProcessingStatus.COMPLETED)
    assert result.layer_rendering == "single"
    with pytest.raises(ValueError):
        # Intentionally invalid input: rejected by the model layer, so it is
        # constructed through validation rather than a typed literal.
        ProcessingResult.model_validate(
            {"id": "j", "status": "completed", "layer_rendering": "duet"}
        )
    # Mixed vocal-layer labels stay evidence annotations in one flat list.
    words = [
        WordTiming(word="a", start_ms=0, end_ms=100, vocal_layer="vocalist_a"),
        WordTiming(word="b", start_ms=100, end_ms=200, vocal_layer="vocalist_b"),
    ]
    result = ProcessingResult(id="j", status=ProcessingStatus.COMPLETED, words=words)
    payload = result.model_dump(mode="json")
    assert payload["layer_rendering"] == "single"
    assert [w["word"] for w in payload["words"]] == ["a", "b"]


def test_redistribute_marks_synthesized_placements_non_acoustic(offline):
    words = ["la", "x", "y", "z", "w", "la"]
    rec = reconcile(words, "la la")
    out = redistribute(fixture_timings(["la", "la"]), rec)
    for row in out[1:5]:
        assert row["synthetic"] is True
        assert row["non_acoustic"] is True
    # Supported rows keep their input evidence and gain no synthetic claim.
    assert "synthetic" not in out[0]
    assert "non_acoustic" not in out[-1]


def test_verification_summary_counts_unasserted_words(offline):
    words = [
        WordTiming(word="a", start_ms=0, end_ms=1),
        WordTiming(word="b", start_ms=1, end_ms=2, verification_state="unchecked"),
    ]
    summary = verification_summary(words)
    assert summary["not_asserted"] == 1
    assert summary["unchecked"] == 1
    assert summary["total"] == 2


# ---------------------------------------------------------------------------
# R6.5 part 1: language retained from the single reconcile ASR pass
# ---------------------------------------------------------------------------


def test_reconcile_carries_detected_language_from_single_asr_pass(offline):
    rec = reconcile(["a"], "a", detected_language="de")
    assert rec.detected_language == "de"
    assert reconcile(["a"], "a").detected_language is None  # never fabricated
    # The language rides on the reconciliation itself, so the reconcile-cache
    # value carries it without a second transcription.
    rec2 = Reconciliation(["a"], [True], [], ["unchecked"], detected_language="ja")
    assert rec2.detected_language == "ja"


def test_mock_transcription_is_marked_non_acoustic(monkeypatch):
    import torch

    from ttml_fixer.services import transcriber as transcriber_mod

    monkeypatch.setattr(transcriber_mod, "MOCK_MODE", True)
    result = transcriber_mod.Transcriber().transcribe_result(torch.zeros(1))
    assert result.is_acoustic is False  # mock output claims no acoustic evidence
    assert result.language is None


def test_transcribe_result_retains_detected_language(monkeypatch):
    import torch

    from ttml_fixer.services import transcriber as transcriber_mod

    class FakeModel:
        def transcribe(self, audio, language=None):
            del audio, language
            return [type("R", (), {"text": "hello world", "language": "en"})()]

    monkeypatch.setattr(transcriber_mod, "MOCK_MODE", False)
    transcriber = transcriber_mod.Transcriber()
    monkeypatch.setattr(transcriber, "model", FakeModel())
    monkeypatch.setattr(transcriber, "_loaded", True)
    result = transcriber.transcribe_result(torch.zeros(16000), 16000)
    assert result.text == "hello world"
    assert result.language == "en"  # retained for reconcile metadata (R6.5)
    assert result.is_acoustic is True


# ---------------------------------------------------------------------------
# R6.5 part 2: MMS_FA abstains explicitly — no fake "a" pronunciation
# ---------------------------------------------------------------------------


def test_romanize_abstains_instead_of_substituting_fake_a():
    from ttml_fixer.services.ctc_aligner import romanize

    # Scoreable Latin text still folds into the MMS label set.
    assert romanize("café") == "cafe"
    assert romanize("it's") == "it's"
    assert romanize("don’t") == "don't"
    assert romanize("U.S.A.") == "usa"
    # Everything MMS_FA cannot score abstains explicitly (never "a").
    for token in ["文", "字", "Я", "مرحبا", "שלום", "😀", "—", "!!!", "", "\U0001f680"]:
        assert romanize(token) is None, repr(token)
        assert romanize(token) != "a"


def _fake_ctc(monkeypatch, spans_by_token):
    """Build a CTCAligner with controlled tokenizer/aligner/emissions fakes."""
    import torch

    from ttml_fixer.services.ctc_aligner import CTCAligner

    aligner = CTCAligner(device="cpu")
    aligner._loaded = True
    seen: list[list[str]] = []

    def tokenizer(batch):
        seen.append(list(batch))
        return [[0] for _ in batch]

    def align(emission, tokens):
        del emission
        out = []
        for token_index, _toks in enumerate(tokens):
            span = spans_by_token[token_index]
            out.append(span)
        return out

    aligner.tokenizer = tokenizer
    aligner.aligner = align
    monkeypatch.setattr(
        aligner, "_emissions", lambda audio, sr: (torch.zeros(20, 5), 0.0)
    )
    return aligner, seen


def _span(start, end, score):
    from types import SimpleNamespace

    return [SimpleNamespace(start=start, end=end, score=score)]


def test_ctc_align_abstains_for_unsupported_scripts(monkeypatch):
    import torch

    aligner, seen = _fake_ctc(monkeypatch, [_span(0, 5, 0.9), _span(5, 10, 0.8)])
    rows = aligner.align(torch.zeros(8000), ["hello", "文", "world"], 8000)

    # The tokenizer never sees a fake placeholder pronunciation (R6.5).
    assert seen == [["hello", "world"]]
    assert [row["word"] for row in rows] == ["hello", "文", "world"]
    assert rows[0]["score"] == 0.9 and rows[2]["score"] == 0.8
    assert rows[1]["ctc_abstained"] is True
    assert rows[1]["score"] is None
    assert rows[1]["start_ms"] is None and rows[1]["end_ms"] is None


def test_ctc_align_abstains_whole_clip_when_nothing_is_scoreable(monkeypatch):
    import torch

    from ttml_fixer.services.ctc_aligner import PronunciationAbstentionError

    aligner, seen = _fake_ctc(monkeypatch, [])
    with pytest.raises(PronunciationAbstentionError) as caught:
        aligner.align(torch.zeros(8000), ["文", "😀"], 8000)
    assert isinstance(caught.value, RuntimeError)  # callers keep primary timings
    assert seen == []  # nothing was scored against a fake pronunciation


def test_ctc_confidence_helpers_ignore_abstained_scores():
    from ttml_fixer.services.ctc_aligner import disagreements, fuse, mean_confidence

    secondary = [
        {"word": "a", "start_ms": 0, "end_ms": 100, "score": 0.8},
        {"word": "文", "start_ms": None, "end_ms": None, "score": None,
         "ctc_abstained": True},
    ]
    assert mean_confidence(secondary) == 0.8
    assert mean_confidence([{"score": None, "ctc_abstained": True}]) == 0.0
    assert mean_confidence([{"score": float("nan")}]) == 0.0  # non-finite is not evidence

    primary = [
        {"word": "a", "start_ms": 10, "end_ms": 90},
        {"word": "文", "start_ms": 100, "end_ms": 300},
    ]
    # Abstained rows have no timing to disagree about and are skipped.
    assert disagreements(primary, secondary) == []
    fused = fuse(primary, secondary)
    assert fused[1]["start_ms"] == 100 and fused[1]["end_ms"] == 300  # primary kept
    assert fused[1]["ctc_abstained"] is True


def test_fuse_retains_primary_evidence_keys():
    from ttml_fixer.services.ctc_aligner import fuse

    primary = [
        {
            "word": "a",
            "start_ms": 0,
            "end_ms": 100,
            "confidence": 0.42,
            "uncertainty_ms": 80.0,
            "source_experts": ["qwen"],
            "provenance": {"extractor": "fixture_v1"},
            "token_mapping": {"kind": "one_to_one"},
        },
    ]
    secondary = [{"word": "a", "start_ms": 400, "end_ms": 500, "score": 1.0}]
    fused = fuse(primary, secondary, weight=0.5)
    row = fused[0]
    # All non-timing evidence from primary survives fusion (R6.4).
    assert row["confidence"] == 0.42
    assert row["uncertainty_ms"] == 80.0
    assert row["source_experts"] == ["qwen"]
    assert row["provenance"] == {"extractor": "fixture_v1"}
    assert row["token_mapping"] == {"kind": "one_to_one"}
    assert row["start_ms"] == 200 and row["end_ms"] == 300  # blended once


def test_calibration_treats_abstained_cross_check_as_no_evidence():
    timing = {"word": "a", "start_ms": 0, "end_ms": 100, "confidence": 0.9}
    abstained = {
        "word": "a", "start_ms": None, "end_ms": None,
        "score": None, "ctc_abstained": True,
    }
    features = boundary_features(timing, secondary=abstained)
    reference = boundary_features(timing, secondary=None)
    # No fake zero confidence, no fake disagreement from the abstention.
    assert features["raw_confidence"] == reference["raw_confidence"] == 0.9
    assert features["disagreement_ms"] == 0.0

    annotated_abstained = annotate_timings([timing], secondary=[abstained])
    annotated_plain = annotate_timings([timing], secondary=[{}])
    assert (
        annotated_abstained[0]["confidence"] == annotated_plain[0]["confidence"]
    ), "abstention must not penalize confidence"


# ---------------------------------------------------------------------------
# R6.7-part: frozen/versioned calibration and formatter adaptation
# ---------------------------------------------------------------------------


def test_calibration_state_is_frozen_and_versioned():
    calibrator = BoundaryCalibrator()
    fingerprint = calibrator.state_fingerprint()
    assert fingerprint["version"] == CALIBRATION_STATE_VERSION
    assert fingerprint["fitted"] is False
    assert fingerprint == calibrator.state_fingerprint()  # deterministic

    other = BoundaryCalibrator()
    assert other.state_fingerprint() == fingerprint  # unfitted state is shared
    # Fitting (existing opt-in API; no new fitting is introduced) is visible
    # in the fingerprint so cache identity can separate the states.
    calibrator.fit([{"score": 0.9, "abs_error_ms": 10.0}])
    fitted = calibrator.state_fingerprint()
    assert fitted["fitted"] is True
    assert fitted["state_digest"] != fingerprint["state_digest"]
    assert fitted == calibrator.state_fingerprint()


def test_formatter_adaptation_is_frozen_by_default(monkeypatch):
    from ttml_fixer.services import formatter as formatter_mod
    from ttml_fixer.services import line_ranker

    monkeypatch.setattr(formatter_mod, "formatter_mode", lambda: "learned")
    words = [
        {"word": word, "start_ms": i * 100, "end_ms": i * 100 + 80}
        for i, word in enumerate(["alpha", "beta", "gamma"])
    ]
    source_lines = [{"index": 0, "text": "alpha beta"}, {"index": 1, "text": "gamma"}]
    before = line_ranker.learned_example_count()
    formatter_mod.Formatter().format_ttml(words, "T", "alpha beta\ngamma", source_lines)
    assert line_ranker.learned_example_count() == before, (
        "rendering must not mutate adaptation state implicitly (R6.7)"
    )


def test_formatter_adaptation_is_explicit_and_versioned(monkeypatch):
    from ttml_fixer.services import formatter as formatter_mod
    from ttml_fixer.services import line_ranker

    monkeypatch.setattr(formatter_mod, "formatter_mode", lambda: "learned")
    words = [
        {"word": word, "start_ms": i * 100, "end_ms": i * 100 + 80}
        for i, word in enumerate(["alpha", "beta", "gamma"])
    ]
    source_lines = [{"index": 0, "text": "alpha beta"}, {"index": 1, "text": "gamma"}]
    before = line_ranker.learned_example_count()
    formatter_mod.Formatter().format_ttml(
        words, "T", "alpha beta\ngamma", source_lines, adapt=True
    )
    assert line_ranker.learned_example_count() > before


def test_formatter_state_is_deterministic_and_versioned(monkeypatch):
    from ttml_fixer.services import formatter as formatter_mod

    monkeypatch.setattr(formatter_mod, "formatter_mode", lambda: "ranker")
    state = formatter_mod.formatter_state()
    assert state == formatter_mod.formatter_state()
    assert state["adaptation_policy"] == "frozen"
    assert state["adaptation_version"] == formatter_mod.FORMATTER_ADAPTATION_VERSION
    assert state["mode"] == "ranker"
