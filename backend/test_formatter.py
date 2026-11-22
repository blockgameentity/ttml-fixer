from __future__ import annotations

from ttml_fixer.services import formatter


def _words(
    count: int,
    breaks: set[int] | None = None,
    punctuation: dict[int, str] | None = None,
):
    breaks = breaks or set()
    punctuation = punctuation or {}
    words = []
    cursor = 0
    for index in range(count):
        start = cursor
        end = start + 400
        words.append(
            {
                "word": punctuation.get(index, f"word{index}"),
                "start_ms": start,
                "end_ms": end,
            }
        )
        cursor = end + (800 if index + 1 in breaks else 100)
    return words


def _flatten(lines):
    return [word for line in lines for word in line]


def test_source_lines_are_preserved_before_local_ranker():
    words = _words(5)
    lines = formatter.group_by_source_lines(
        words,
        "one two\nthree four five",
        source_lines=[
            {"index": 4, "text": "one two"},
            {"index": 9, "text": "three four five"},
        ],
    )

    assert lines is not None
    assert [len(line) for line in lines] == [2, 3]
    assert lines[0][0]["source_line_index"] == 4
    assert lines[1][0]["source_line_index"] == 9
    flattened = _flatten(lines)
    assert [word["word"] for word in flattened] == [word["word"] for word in words]
    assert [word["start_ms"] for word in flattened] == [word["start_ms"] for word in words]


def test_ranker_prefers_strong_pause_and_punctuation():
    words = _words(8, breaks={4}, punctuation={3: "phrase."})
    lines = formatter.group_by_ranker(
        words,
        target_words=4,
        min_words=2,
        max_words=6,
        gap_ms=700,
    )

    assert [len(line) for line in lines] == [4, 4]
    assert _flatten(lines) == words


def test_ranker_respects_maximum_and_preserves_every_word():
    words = _words(23)
    lines = formatter.group_by_ranker(
        words,
        target_words=5,
        min_words=2,
        max_words=6,
    )

    assert all(1 <= len(line) <= 6 for line in lines)
    assert _flatten(lines) == words
    assert len(_flatten(lines)) == len(words)


def test_deterministic_mode_uses_pause_baseline(monkeypatch):
    words = _words(7, breaks={2, 5})
    monkeypatch.setattr(formatter, "formatter_mode", lambda: "deterministic")
    output = formatter.Formatter().format_ttml(words)

    assert output.count("<p ") == 3
    assert output.count("<span ") == 7


def test_formatter_renders_ranker_without_model_lifecycle():
    words = _words(4)
    output = formatter.Formatter().format_ttml(words)

    assert output.count("<span ") == 4
    assert "word0" in output
    assert "word3" in output


def test_ranker_uses_display_width_as_a_soft_feature():
    words = _words(8)
    words[2]["word"] = "supercalifragilistic"
    lines = formatter.group_by_ranker(
        words,
        target_words=4,
        min_words=2,
        max_words=6,
        target_chars=18,
        min_chars=8,
        max_chars=24,
    )

    assert _flatten(lines) == words
    assert all(formatter.line_display_width(line) <= 45 for line in lines)
    assert len(lines) >= 2


def test_learned_mode_uses_xgboost_prior_and_keeps_invariants(monkeypatch):
    words = _words(12, breaks={4, 8}, punctuation={3: "phrase."})
    monkeypatch.setattr(formatter, "formatter_mode", lambda: "learned")
    output = formatter.Formatter().format_ttml(words)

    assert output.count("<span ") == len(words)
    assert output.count("<p ") >= 2
    grouped = formatter.group_by_ranker(words, use_learned=True)
    assert _flatten(grouped) == words


def test_ranker_enforces_minimum_on_first_nonfinal_line():
    words = _words(9, breaks={1})
    lines = formatter.group_by_ranker(
        words,
        target_words=4,
        min_words=3,
        max_words=6,
    )

    assert all(len(line) >= 3 for line in lines[:-1])
    assert _flatten(lines) == words


def test_explicit_max_words_clamps_target_instead_of_raising_maximum():
    words = _words(10)
    lines = formatter.group_by_ranker(
        words,
        target_words=7,
        min_words=1,
        max_words=3,
    )

    assert all(len(line) <= 3 for line in lines)
    assert _flatten(lines) == words
