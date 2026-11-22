"""Deterministic TTML formatting and constrained line-break ranking.

Word timings are produced by the speech and alignment stages; this module only
decides where presentation lines break and renders trusted TTML. Supplied
source lines are always preferred.

XML rendering contract (R6):

* Characters XML 1.0 cannot represent at all (C0 controls other than
  tab/LF/CR, U+FFFE/U+FFFF, lone surrogates) are **rejected explicitly** with
  :class:`IllegalXmlCharacterError`. Character references to them are
  themselves ill-formed, and silently stripping them would rewrite user
  lyrics and desynchronize span text from the word list.
* Characters XML parsing rewrites (literal ``\r`` in element text; tab,
  newline and ``\r`` in attribute values) are emitted as character
  references (``&#13;`` etc.) so they **round-trip exactly**.
* Everything else (``& < > "``, Unicode, markup-looking text) is escaped and
  round-trips exactly; no input can inject markup.

When source lines are unavailable, ``group_by_ranker`` scores a constrained
lattice of legal line breaks using timing gaps, punctuation, display width,
lexical cues and optional XGBoost boundary probabilities. ``group_by_gaps``
remains the simple deterministic fallback and is useful as an ablation
baseline.

Optional learned adaptation is frozen and versioned (R6.7): rendering never
mutates the learned model implicitly, so shared deployments with the same
inputs reproduce identical output. Opt-in adaptation is explicit
(``Formatter.format_ttml(..., adapt=True)``) and versioned by
:data:`FORMATTER_ADAPTATION_VERSION`.
"""

from __future__ import annotations

import logging
import re
import threading

from ..constants import (
    formatter_gap_ms,
    formatter_max_chars,
    formatter_max_words,
    formatter_min_chars,
    formatter_min_words,
    formatter_mode,
    formatter_target_chars,
    formatter_target_words,
)
from .line_ranker import (
    boundary_features,
    learned_boundary_score,
    line_display_width,
    observe_source_lines,
)

logger = logging.getLogger(__name__)

TTML_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<tt xmlns="http://www.w3.org/ns/ttml"
    xmlns:tts="http://www.w3.org/ns/ttml#styling"
    xmlns:ttp="http://www.w3.org/ns/ttml#parameter"
    ttp:timeBase="media"
    xml:lang="en">
  <head>
    <styling>
      <style xml:id="s1" tts:textAlign="center" tts:fontFamily="sans-serif"
             tts:fontSize="24px" tts:color="white"/>
    </styling>
  </head>
  <body>
    <div>
{lines}
    </div>
  </body>
</tt>"""

SPAN_TEMPLATE = '        <span begin="{start_ms}ms" end="{end_ms}ms">{word}</span>'

LINE_TEMPLATE = """      <p xml:id="{pid}" style="s1" begin="{begin_ms}ms" end="{end_ms}ms"{source_attrs}>
{spans}
      </p>"""

_TERMINAL_PUNCTUATION = re.compile(r"[.!?…。！？]$")
_SOFT_PUNCTUATION = re.compile(r"[,;:，；：]$")

#: Version of the optional learned line-break adaptation policy (R6.7).
#: The policy is frozen: rendering never mutates the learned model implicitly,
#: so shared results stay reproducible. Opt-in adaptation must be explicit and
#: is versioned here.
FORMATTER_ADAPTATION_VERSION = 1

#: Characters XML 1.0 cannot represent at all (Char production): C0 controls
#: except tab/LF/CR, the noncharacters U+FFFE/U+FFFF, and lone surrogates.
#: A character reference to one of these is itself ill-formed in XML 1.0, so
#: they cannot be represented in any well-formed document.
_ILLEGAL_XML_CHARS = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


class IllegalXmlCharacterError(ValueError):
    """Input contains a character that XML 1.0 cannot represent.

    Rendering rejects these explicitly (R6) instead of emitting malformed XML
    or silently stripping user lyrics. The message names only the code point
    and the location kind, never the surrounding lyric text.
    """

    def __init__(self, character: str, location: str) -> None:
        self.code_point = ord(character)
        self.location = location
        super().__init__(
            f"illegal XML 1.0 character U+{self.code_point:04X} in {location}"
        )


def _reject_illegal(value: str, location: str) -> None:
    """Raise :class:`IllegalXmlCharacterError` for XML-1.0-illegal input."""
    match = _ILLEGAL_XML_CHARS.search(value)
    if match is not None:
        raise IllegalXmlCharacterError(match.group(), location)


def _escape_text(value: str, location: str = "word text") -> str:
    """Escape element text so it round-trips exactly through XML parsing.

    ``&``/``<``/``>`` are entity-escaped and ``\r`` is emitted as the
    character reference ``&#13;`` because XML line-end normalization rewrites
    a literal CR to LF; character references are exempt from that rewrite.
    ``\t`` and ``\n`` survive XML parsing literally and stay literal.
    """
    _reject_illegal(value, location)
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\r", "&#13;")
    )


def _escape_attr(value: str, location: str = "source text") -> str:
    """Escape an attribute value so it round-trips exactly.

    Attribute-value normalization rewrites literal tab/newline/CR to spaces,
    so all three are emitted as character references
    (``&#9;``/``&#10;``/``&#13;``), which are exempt from the rewrite.
    """
    _reject_illegal(value, location)
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("\t", "&#9;")
        .replace("\n", "&#10;")
        .replace("\r", "&#13;")
    )


def _safe_timing(word: dict) -> tuple[int, int]:
    """Return a canonical, non-negative interval for a rendered word."""
    try:
        start = max(0, int(round(float(word.get("start_ms", 0)))))
    except (TypeError, ValueError):
        start = 0
    try:
        end = int(round(float(word.get("end_ms", start + 1))))
    except (TypeError, ValueError):
        end = start + 1
    return start, max(start + 1, end)


def _source_attrs(line: list[dict]) -> str:
    """Build optional source-line attributes without leaking lyric text in IDs."""
    if not line or "source_line_index" not in line[0]:
        return ""
    try:
        source_index = int(line[0]["source_line_index"])
    except (TypeError, ValueError):
        return ""
    source_text = str(line[0].get("source_line_text", ""))
    escaped_text = _escape_attr(source_text)
    return (
        f' data-source-line="{source_index}"'
        f' data-source-text="{escaped_text}"'
    )


def render_ttml(lines: list[list[dict]]) -> str:
    """Render grouped word timings as a TTML document."""
    rendered = []
    for i, line in enumerate(lines, start=1):
        if not line:
            continue
        safe_words = []
        for word in line:
            start_ms, end_ms = _safe_timing(word)
            safe_words.append((word, start_ms, end_ms))
        spans = "\n".join(
            SPAN_TEMPLATE.format(
                start_ms=start_ms,
                end_ms=end_ms,
                word=_escape_text(str(word.get("word", ""))),
            )
            for word, start_ms, end_ms in safe_words
        )
        begin_ms = safe_words[0][1]
        end_ms = max(end for _word, _start, end in safe_words)
        rendered.append(
            LINE_TEMPLATE.format(
                pid=f"L{i}",
                begin_ms=begin_ms,
                end_ms=end_ms,
                source_attrs=_source_attrs(line),
                spans=spans,
            )
        )
    return TTML_TEMPLATE.format(lines="\n".join(rendered))


def group_by_gaps(
    word_timings: list[dict],
    gap_ms: int = 700,
    max_words: int = 10,
) -> list[list[dict]]:
    """Group words at pauses, with a hard maximum line length.

    This is the intentionally simple Phase 1 baseline. It is deterministic,
    has no model or external process dependency, and always consumes every
    input word exactly once.
    """
    if not word_timings:
        return []

    lines: list[list[dict]] = [[word_timings[0]]]
    for prev, cur in zip(word_timings, word_timings[1:], strict=False):
        _prev_start, prev_end = _safe_timing(prev)
        cur_start, _cur_end = _safe_timing(cur)
        gap = cur_start - prev_end
        if gap >= gap_ms or len(lines[-1]) >= max_words:
            lines.append([cur])
        else:
            lines[-1].append(cur)
    return lines


def group_by_line_lengths(
    word_timings: list[dict], lengths: list[int]
) -> list[list[dict]] | None:
    """Split word timings into lines of exact word counts."""
    if not lengths or any(n <= 0 for n in lengths):
        return None
    if sum(lengths) != len(word_timings):
        return None

    lines = []
    index = 0
    for length in lengths:
        lines.append(word_timings[index : index + length])
        index += length
    return lines


def group_by_source_lines(
    word_timings: list[dict],
    lyrics: str,
    source_lines: list[dict] | None = None,
) -> list[list[dict]] | None:
    """Group words using line breaks already supplied by the user/provider."""
    records: list[tuple[int, str]] = []
    if source_lines:
        for ordinal, source in enumerate(source_lines):
            text = str(source.get("text", ""))
            if not text.strip():
                continue
            try:
                index = int(source.get("index", ordinal))
            except (TypeError, ValueError):
                index = ordinal
            records.append((index, text))
    elif lyrics:
        records = [
            (index, line)
            for index, line in enumerate(lyrics.splitlines())
            if line.strip()
        ]
    if not records:
        return None

    lengths = [len(text.split()) for _index, text in records]
    grouped = group_by_line_lengths(word_timings, lengths)
    if grouped is None:
        return None

    return [
        [
            {
                **word,
                "source_line_index": source_index,
                "source_line_text": source_text,
            }
            for word in line
        ]
        for line, (source_index, source_text) in zip(grouped, records, strict=False)
    ]


def _boundary_score(
    word_timings: list[dict],
    break_index: int,
    gap_ms: int,
    *,
    use_learned: bool = False,
) -> float:
    """Score a possible break using acoustic, textual and learned signals."""
    if break_index <= 0 or break_index >= len(word_timings):
        return 0.0

    features = boundary_features(word_timings, break_index, gap_ms)
    (
        gap_ratio,
        gap_curve,
        terminal,
        soft,
        previous_function,
        current_function,
        capitalization,
        previous_width,
        current_width,
        duration_ratio,
        confidence,
        uncertainty,
        onset,
        beat,
    ) = features

    # The gap curve saturates so a very long instrumental gap does not dominate
    # every other feature. The remaining signals make the old ranker sensitive
    # to phrase grammar, line readability and optional acoustic diagnostics.
    score = 2.1 * min(1.0, gap_ratio / 1.25) + 1.0 * gap_curve
    score += 2.25 * terminal + 0.7 * soft
    score -= 1.15 * previous_function + 0.85 * current_function
    score += 0.25 * capitalization
    score += 0.35 * onset + 0.25 * beat
    score -= 0.2 * previous_width + 0.1 * current_width
    score += 0.08 * min(1.5, duration_ratio)
    score += 0.15 * confidence - 0.35 * uncertainty
    if use_learned:
        # Keep the learned model subordinate to the safety-oriented hand-built
        # score. The DP remains globally constrained even when the model is cold.
        score += 0.9 * learned_boundary_score(word_timings, break_index, gap_ms)
    return score


def _segment_score(
    word_timings: list[dict],
    start: int,
    end: int,
    target_words: int,
    min_words: int,
    max_words: int,
    gap_ms: int,
    target_chars: int,
    min_chars: int,
    max_chars: int,
    use_learned: bool,
) -> float:
    """Score one legal line segment for the constrained dynamic program."""
    length = end - start
    segment = word_timings[start:end]
    width = line_display_width(segment)
    score = 1.5 - 0.42 * abs(length - target_words)
    score -= 0.07 * abs(width - target_chars)
    if width < min_chars and end < len(word_timings):
        score -= 0.035 * (min_chars - width)
    if width > max_chars:
        score -= 0.09 * (width - max_chars)
    if length < min_words and end < len(word_timings):
        score -= 2.5 * (min_words - length)
    if length == max_words:
        score -= 0.1
    if start:
        # Every extra line has a small cost. Strong pauses and punctuation must
        # earn their break rather than causing gratuitous short lines.
        score += _boundary_score(
            word_timings,
            start,
            gap_ms,
            use_learned=use_learned,
        ) - 1.8
    last_word = str(segment[-1].get("word", "")).rstrip() if segment else ""
    if _TERMINAL_PUNCTUATION.search(last_word):
        score += 0.35
    elif _SOFT_PUNCTUATION.search(last_word):
        score += 0.1
    return score


def group_by_ranker(
    word_timings: list[dict],
    *,
    target_words: int | None = None,
    min_words: int | None = None,
    max_words: int | None = None,
    gap_ms: int | None = None,
    target_chars: int | None = None,
    min_chars: int | None = None,
    max_chars: int | None = None,
    use_learned: bool = False,
) -> list[list[dict]]:
    """Choose legal line breaks with a constrained feature-rich ranker.

    The ranker evaluates every segment between ``min_words`` and
    ``max_words`` and uses dynamic programming to select the globally best
    monotonic segmentation. It uses timing gaps, punctuation, approximate
    display width, function-word boundaries, confidence, optional onset/beat
    diagnostics, and an optional learned boundary prior. It cannot drop,
    duplicate, reorder, or edit words because it only returns input slices.
    """
    if not word_timings:
        return []

    maximum = max(1, int(max_words if max_words is not None else formatter_max_words()))
    target = max(1, min(int(target_words if target_words is not None else formatter_target_words()), maximum))
    minimum = max(1, min(int(min_words if min_words is not None else formatter_min_words()), maximum))
    gap = max(1, int(gap_ms if gap_ms is not None else formatter_gap_ms()))
    target_width = max(1, int(target_chars if target_chars is not None else formatter_target_chars()))
    maximum_width = max(target_width, int(max_chars if max_chars is not None else formatter_max_chars()))
    minimum_width = max(1, min(int(min_chars if min_chars is not None else formatter_min_chars()), maximum_width))
    target = min(target, maximum)

    count = len(word_timings)
    scores = [float("-inf")] * (count + 1)
    previous: list[int | None] = [None] * (count + 1)
    scores[0] = 0.0

    for end in range(1, count + 1):
        first_start = max(0, end - maximum)
        for start in range(first_start, end):
            length = end - start
            # Short intermediate lines are usually phrase splits. The final
            # line is allowed to be short so songs do not gain a forced blank
            # or overlong preceding line.
            if length < minimum and end < count:
                continue
            if scores[start] == float("-inf"):
                continue
            candidate = scores[start] + _segment_score(
                word_timings,
                start,
                end,
                target,
                minimum,
                maximum,
                gap,
                target_width,
                minimum_width,
                maximum_width,
                use_learned,
            )
            if candidate > scores[end]:
                scores[end] = candidate
                previous[end] = start

    if previous[count] is None:
        logger.warning("Line-break ranker found no legal segmentation; using gaps")
        return group_by_gaps(word_timings, gap_ms=gap, max_words=maximum)

    lengths: list[int] = []
    cursor = count
    while cursor:
        start = previous[cursor]
        if start is None:
            logger.warning("Line-break ranker backtracking failed; using gaps")
            return group_by_gaps(word_timings, gap_ms=gap, max_words=maximum)
        lengths.append(cursor - start)
        cursor = start
    lengths.reverse()
    return group_by_line_lengths(word_timings, lengths) or group_by_gaps(
        word_timings, gap_ms=gap, max_words=maximum
    )


class Formatter:
    """Local TTML formatter with deterministic and learned ranker modes."""

    def __init__(self, model_id: str | None = None, device: str = "cpu"):
        # Keep the historical arguments source-compatible for integrations that
        # construct Formatter directly. They are intentionally ignored.
        self.model_id = model_id
        self.device = device

    def format_ttml(
        self,
        word_timings: list[dict],
        title: str = "Lyrics",
        lyrics: str | None = None,
        source_lines: list[dict] | None = None,
        *,
        adapt: bool = False,
    ) -> str:
        """Convert word timings into TTML using source lines or local ranking.

        ``adapt=True`` explicitly opts into learning from supplied source
        lines in learned mode. Adaptation is frozen by default (R6.7) so
        shared results stay reproducible; the policy is versioned by
        :data:`FORMATTER_ADAPTATION_VERSION`.
        """
        del title
        if not word_timings:
            return render_ttml([])

        lines = group_by_source_lines(word_timings, lyrics or "", source_lines)
        if lines is not None:
            # Supplied line breaks are trusted for this render. They are also
            # free supervision for the optional learned ranker, but adaptation
            # is frozen unless explicitly requested (R6.7).
            if adapt and formatter_mode() == "learned":
                logger.info(
                    "Adapting learned ranker from supplied source lines "
                    "(adaptation policy version %d).",
                    FORMATTER_ADAPTATION_VERSION,
                )
                observe_source_lines(word_timings, lines, formatter_gap_ms())
            logger.info(
                "Grouped %d words into %d supplied source lines.",
                len(word_timings),
                len(lines),
            )
            return render_ttml(lines)

        try:
            if formatter_mode() == "deterministic":
                lines = group_by_gaps(
                    word_timings,
                    gap_ms=formatter_gap_ms(),
                    max_words=formatter_max_words(),
                )
            else:
                lines = group_by_ranker(
                    word_timings,
                    use_learned=formatter_mode() == "learned",
                )
            logger.info(
                "Grouped %d words into %d lines using %s formatting.",
                len(word_timings),
                len(lines),
                formatter_mode(),
            )
        except Exception as error:  # pragma: no cover - defensive boundary
            logger.warning("Line-break ranker failed, using gap grouping: %s", error)
            lines = group_by_gaps(word_timings)
        return render_ttml(lines)


def formatter_state() -> dict:
    """Deterministic, versioned formatter identity for cache keys (R6.7).

    ROADMAP §4.2 requires formatter state in cache identity: results rendered
    under a different mode or adaptation-policy version must not share cache
    entries. The frozen adaptation policy makes this state reproducible.
    """
    return {
        "mode": formatter_mode(),
        "adaptation_policy": "frozen",
        "adaptation_version": FORMATTER_ADAPTATION_VERSION,
    }


_formatter: Formatter | None = None
_formatter_lock = threading.Lock()


def get_formatter(model_id: str | None = None) -> Formatter:
    """Get or create the process-wide local formatter."""
    global _formatter
    with _formatter_lock:
        if _formatter is None:
            _formatter = Formatter(model_id=model_id)
        return _formatter
