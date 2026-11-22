from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


def candidate(provider: str, lyrics: str, *, title: str = "Song", duration_ms: int = 180_000):
    from ttml_fixer.services.lyrics_providers import LyricsCandidate

    return LyricsCandidate(
        provider=provider,
        track_name=title,
        artists=["Artist"],
        duration_ms=duration_ms,
        plain_lyrics=lyrics,
        license_or_terms="test-only fixture terms",
    )


def test_provider_consensus_aligns_omitted_line_and_surfaces_dispute():
    from ttml_fixer.services.lyrics_providers import build_line_consensus

    spans = build_line_consensus([
        candidate("a", "one\ntwo\nthree"),
        candidate("b", "one\nthree"),
        candidate("c", "one\ntoo\nthree"),
    ])
    assert [span.text for span in spans] == ["one", "two", "three"]
    assert spans[1].disputed is True
    assert spans[1].state == "uncertain"
    assert "too" in spans[1].alternatives


def test_provider_consensus_rejects_wrong_version_before_text_selection():
    from ttml_fixer.services.lyrics_providers import resolve_provider_consensus

    result = resolve_provider_consensus(
        [candidate("wrong", "lyrics", title="Song (Live)", duration_ms=240_000)],
        title="Song",
        artists=["Artist"],
        duration_ms=180_000,
    )
    assert result.selected is None
    assert result.decision == "reject"


def test_lattice_expands_display_token_and_collapses_spoken_timings():
    from ttml_fixer.services.lyric_lattice import (
        alignment_words_for_plan,
        build_alignment_plan,
        build_lattice,
        collapse_alignment_timings,
    )

    tokens = build_lattice("I'm IDK (yeah) [Chorus]")
    assert tokens[2].vocal_layer == "backing"
    assert tokens[3].state == "unsung"
    plan = build_alignment_plan(tokens[:2])
    words = alignment_words_for_plan(plan)
    # The aligner consumes spoken words, while collapse_alignment_timings()
    # maps their spans back to the two display tokens.
    assert words == ["i", "am", "eye", "dee", "kay"]
    rows = [
        {"word": word, "start_ms": i * 100, "end_ms": i * 100 + 90}
        for i, word in enumerate(words)
    ]
    collapsed = collapse_alignment_timings(rows, plan)
    assert [row["word"] for row in collapsed] == ["I'm", "IDK"]
    assert collapsed[0]["start_ms"] == 0
    assert collapsed[0]["end_ms"] == 190
    assert collapsed[1]["pronunciation_kind"] == "shorthand_expansion"


def test_reconcile_lattice_has_explicit_states_without_deleting_tokens():
    from ttml_fixer.services.lyric_check import reconcile_lattice
    from ttml_fixer.services.lyric_lattice import build_lattice

    tokens, reconciliation = reconcile_lattice(
        build_lattice("hello extra words never sung"),
        "hello",
    )
    assert len(tokens) == 5
    assert tokens[0].state == "sung"
    assert all(token.state == "unsung" for token in tokens[1:])
    assert reconciliation.token_states[0] == "sung"


def test_recording_gate_rejects_duration_and_version_conflicts():
    from ttml_fixer.services.lyrics_providers import recording_identity_gate, version_tags

    decision = recording_identity_gate(
        title="Song",
        artists=["Artist"],
        candidate_title="Song (Remix)",
        candidate_artists=["Artist"],
        expected_duration_ms=180_000,
        observed_duration_ms=240_000,
        expected_version=version_tags("Song"),
        candidate_version=version_tags("Song (Remix)"),
    )
    assert decision.accepted is False
    assert "duration_conflict" in decision.reasons
    assert "version_tags_conflict" in decision.reasons


def test_version_tags_keep_explicit_clean_and_censored_recordings_distinct():
    from ttml_fixer.services.lyrics_providers import version_tags

    explicit = version_tags("Song (Explicit)")
    clean = version_tags("Song (Clean)")
    censored = version_tags("Song (Censored)")

    assert explicit == frozenset({"explicit"})
    assert clean == frozenset({"clean"})
    assert censored == frozenset({"censored"})
    assert len({explicit, clean, censored}) == 3


def test_recording_gate_accepts_artist_wrapped_title_when_duration_matches():
    from ttml_fixer.services.lyrics_providers import recording_identity_gate

    decision = recording_identity_gate(
        title=";< Leaving",
        artists=["midwxst", "junoes", "greyrock"],
        candidate_title="midwxst - ;c Leaving (p junoes+greyrock)",
        candidate_artists=[],
        expected_duration_ms=107_000,
        observed_duration_ms=106_880,
    )

    assert decision.accepted is True
    assert "partial_title" in decision.reasons
    assert "duration_within_tolerance" in decision.reasons


def test_recording_gate_accepts_primary_youtube_topic_artist_for_collaboration():
    from ttml_fixer.services.lyrics_providers import recording_identity_gate

    decision = recording_identity_gate(
        title="Pro",
        artists=["4TUNAT", "Mascey"],
        candidate_title="Pro",
        candidate_artists=["4TUNAT - Topic"],
        expected_duration_ms=146_000,
        observed_duration_ms=146_000,
    )

    assert decision.accepted is True
    assert "artist_match" in decision.reasons


def test_recording_gate_rejects_noisy_title_that_only_contains_expected_tokens():
    from ttml_fixer.services.lyrics_providers import recording_identity_gate

    decision = recording_identity_gate(
        title="Pictures/Collide",
        candidate_title=(
            "IM Global / Sycamore Pictures / DMG Entertainment / "
            "Silver Pictures (Collide)"
        ),
        expected_duration_ms=115_000,
        observed_duration_ms=115_000,
    )

    assert decision.accepted is False
    assert "title_conflict" in decision.reasons


def test_recording_gate_still_rejects_unrelated_title_with_matching_duration():
    from ttml_fixer.services.lyrics_providers import recording_identity_gate

    decision = recording_identity_gate(
        title="Vogue",
        candidate_title="Shame",
        expected_duration_ms=124_000,
        observed_duration_ms=123_947,
    )

    assert decision.accepted is False
    assert "title_conflict" in decision.reasons


def test_word_timing_exposes_vocal_layer_and_pronunciation_provenance():
    from ttml_fixer.models import WordTiming

    word = WordTiming(
        word="IDK",
        start_ms=0,
        end_ms=200,
        vocal_layer="backing",
        pronunciation_path="eye dee kay",
        pronunciation_kind="shorthand_expansion",
        pronunciation_tokens=["eye", "dee", "kay"],
    )
    assert word.vocalist_or_layer == "backing"
    assert word.vocal_layer == "backing"


def test_provider_collection_is_concurrent_and_drops_failures():
    from ttml_fixer.services.lyrics_providers import collect_provider_candidates

    class FakeProvider:
        name = "fake"

        async def search(self, **kwargs):
            return [candidate(self.name, "hello")]

    class BrokenProvider:
        name = "broken"

        async def search(self, **kwargs):
            raise RuntimeError("offline")

    result = asyncio.run(collect_provider_candidates(
        [FakeProvider(), BrokenProvider()], title="Song", artists=["Artist"]
    ))
    assert [item.provider for item in result] == ["fake"]
