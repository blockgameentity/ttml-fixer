"""R1.5 XML escaping property tests for the TTML formatter output.

Generated strings come from deterministic seeded character-class pools. No
network, no model weights, no torch. ``xml.etree.ElementTree`` is the
well-formedness oracle: rendered documents must parse, and span text (and the
``data-source-text`` attribute) must round-trip exactly, so no input can
inject markup or be silently rewritten.

Character-class coverage (see the pools below):

* ``& < > " '`` and entity/PI/CDATA-looking strings, ``{ } %`` format-looking
  strings: must round-trip exactly (passing property tests).
* Unicode: Latin-1 accents, Cyrillic, CJK, Hebrew/Arabic, emoji, combining
  marks, NBSP, U+2028, ZWSP: must round-trip exactly (passing).
* ``\\t``/``\\n`` in element text: XML-legal and preserved (passing).
* Control characters illegal in XML 1.0 (NUL..\\x08, \\x0B, \\x0C,
  \\x0E..\\x1F, U+FFFE, U+FFFF, lone surrogates): rejected explicitly with a
  typed ``IllegalXmlCharacterError``: character references to them are
  themselves ill-formed in XML 1.0, and stripping would silently rewrite
  lyrics, so the formatter refuses to emit a malformed or lossy document
  (R6 fix; covered by the typed-rejection tests below).
* Characters XML parsers normalize (``\\r`` in text; ``\\t``/``\\n``/``\\r`` in
  attributes): emitted as character references (``&#13;`` etc.) so they
  round-trip exactly instead of being silently rewritten (R6 fix).
"""

from __future__ import annotations

import logging
import random
import string
import xml.etree.ElementTree as ET

import pytest

from ttml_fixer.services.formatter import (
    Formatter,
    IllegalXmlCharacterError,
    group_by_source_lines,
    render_ttml,
)

logger = logging.getLogger(__name__)

SEEDS = [0, 1, 2, 3, 5, 8, 13, 21]
TTML_NS = "{http://www.w3.org/ns/ttml}"

#: XML-1.0-legal characters that must round-trip in element text. Excludes
#: ``\\r`` (normalized by XML parsing; pinned by the xfail below) and the
#: XML-illegal control characters / noncharacters (pinned by the other xfail).
TEXT_CHARS = (
    list(string.ascii_letters + string.digits)
    + list("&<>\"'{}%\\/[]()!?,.-_+=*#@~^$|`:;")
    + ["\t", "\n", " ", "  ", "\u00a0", "\u2028", "\u200b", "\u2019", "\u00e9",
       "\u00fc", "\u00df", "\u042f", "\u6587", "\u5b57", "\ud55c", "\u0645",
       "\u05d0", "\U0001f600", "\U0001f680", "e\u0301", "\u00ab", "\u00bb"]
)

#: Attribute-safe subset: additionally excludes the whitespace characters that
#: XML attribute-value normalization rewrites (pinned by xfail).
ATTR_CHARS = [c for c in TEXT_CHARS if c not in ("\t", "\n")]

#: Words for source-line tests must not contain split-whitespace (Python's
#: str.split() also splits NBSP/U+2028), because group_by_source_lines maps
#: words to a source line via text.split().
ATTR_WORD_CHARS = [c for c in ATTR_CHARS if not c.isspace()]

EDGE_STRINGS = [
    "",
    "&amp;",
    "&lt;",
    "&gt;",
    "&quot;",
    "&#38;",
    "&#x41;",
    "<!-- comment -->",
    "]]>",
    "<?xml version='1.0'?>",
    "</span><span>injected</span>",
    "{word}",
    "{start_ms}",
    "{{literal}}",
    "%s%d",
    "\\backslash\\",
    'single \' quote',
    'double " quote',
    "mixed \"'<>& text",
    "\u00a0nbsp\u00a0",
    "\u2028line\u2028",
    "e\u0301moji\U0001f600",
    "文\t字\n",
]

ILLEGAL_XML_CHARS = ["\x00", "\x01", "\x08", "\x0b", "\x0c", "\x1f", "\ufffe", "\uffff"]
NORMALIZED_XML_CHARS = ["\r", "\r\n"]


def gen_text(rng: random.Random, count: int) -> list[str]:
    return ["".join(rng.choice(TEXT_CHARS) for _ in range(rng.randint(0, 10))) for _ in range(count)]


def gen_attr_text(rng: random.Random) -> str:
    return "".join(rng.choice(ATTR_CHARS) for _ in range(rng.randint(0, 30)))


def fixture_lines(rng: random.Random) -> list[list[dict]]:
    lines = []
    for _ in range(rng.randint(1, 3)):
        words = gen_text(rng, rng.randint(1, 4))
        cursor = rng.randint(0, 500)
        line = []
        for word in words:
            line.append({"word": word, "start_ms": cursor, "end_ms": cursor + 80})
            cursor += 100
        lines.append(line)
    return lines


def span_texts(document: str) -> list[str]:
    # The parsed document is this module's own deterministic render_ttml
    # output, never untrusted input; ET is the well-formedness oracle here.
    root = ET.fromstring(document)  # noqa: S314
    return [span.text or "" for span in root.findall(f".//{TTML_NS}span")]


def render_or_none(lines: list[list[dict]]) -> str | None:
    """Render, tolerating an explicit rejection as an acceptable outcome."""
    try:
        return render_ttml(lines)
    except Exception as error:  # explicit rejection is acceptable
        logger.info("render_ttml explicitly rejected input: %s", error)
        return None


def flatten(lines: list[list[dict]]) -> list[dict]:
    return [word for line in lines for word in line]


# ---------------------------------------------------------------------------
# Property tests: well-formed output and exact text round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_render_ttml_round_trips_generated_xml_text_exactly(seed):
    rng = random.Random(seed)
    for _case in range(25):
        lines = fixture_lines(rng)
        document = render_ttml(lines)
        words = [word["word"] for word in flatten(lines)]
        assert span_texts(document) == words  # order preserved exactly


@pytest.mark.parametrize("seed", SEEDS)
def test_format_ttml_produces_wellformed_document_with_ordered_spans(seed, monkeypatch):
    from ttml_fixer.services import formatter as formatter_mod

    monkeypatch.setattr(formatter_mod, "formatter_mode", lambda: "deterministic")
    rng = random.Random(seed)
    for _case in range(15):
        lines = fixture_lines(rng)
        words = flatten(lines)
        document = Formatter().format_ttml(words, "Title")
        texts = span_texts(document)
        assert texts == [word["word"] for word in words]  # every word exactly once
        assert len(texts) == len(words)


@pytest.mark.parametrize("seed", SEEDS)
def test_source_text_attribute_round_trips_generated_text_exactly(seed):
    rng = random.Random(seed)
    for _case in range(15):
        count = rng.randint(1, 4)
        words = [
            {"word": "".join(rng.choice(ATTR_WORD_CHARS) for _ in range(rng.randint(1, 8))),
             "start_ms": i * 100, "end_ms": i * 100 + 80}
            for i in range(count)
        ]
        source_text = " ".join(word["word"] for word in words)
        lines = group_by_source_lines(
            words, source_text, [{"index": 3, "text": source_text}]
        )
        assert lines is not None
        document = render_ttml(lines)
        root = ET.fromstring(document)  # noqa: S314
        paragraphs = root.findall(f".//{TTML_NS}p")
        assert len(paragraphs) == 1
        assert paragraphs[0].attrib["data-source-line"] == "3"
        assert paragraphs[0].attrib["data-source-text"] == source_text


def test_edge_strings_round_trip_and_inject_no_markup():
    words = [
        {"word": value, "start_ms": i * 100, "end_ms": i * 100 + 80}
        for i, value in enumerate(EDGE_STRINGS)
    ]
    document = render_ttml([words])
    root = ET.fromstring(document)  # noqa: S314
    assert span_texts(document) == EDGE_STRINGS
    # No injected elements: exactly one <p> and one <span> per input word.
    assert len(root.findall(f".//{TTML_NS}p")) == 1
    assert len(root.findall(f".//{TTML_NS}span")) == len(EDGE_STRINGS)


def test_quote_bearing_source_attributes_do_not_escape_the_element():
    text = 'say "hi" & <bye> it\'s'
    tokens = text.split()
    words = [
        {"word": token, "start_ms": i * 100, "end_ms": i * 100 + 80}
        for i, token in enumerate(tokens)
    ]
    lines = group_by_source_lines(words, text, [{"index": 0, "text": text}])
    assert lines is not None
    root = ET.fromstring(render_ttml(lines))  # noqa: S314
    paragraphs = root.findall(f".//{TTML_NS}p")
    assert paragraphs[0].attrib["data-source-text"] == text


# ---------------------------------------------------------------------------
# R6 XML repairs: illegal characters rejected, normalized characters referenced
# ---------------------------------------------------------------------------


def test_illegal_xml_characters_must_not_yield_malformed_documents():
    for raw in ILLEGAL_XML_CHARS:
        word = {"word": f"a{raw}b", "start_ms": 0, "end_ms": 100}
        document = render_or_none([[word]])
        if document is None:
            logger.info("explicit rejection for %r is an acceptable outcome", raw)
            continue
        ET.fromstring(document)  # noqa: S314  # must be well-formed


def test_xml_normalized_characters_must_round_trip_exactly():
    for raw in NORMALIZED_XML_CHARS:
        word = {"word": f"a{raw}b", "start_ms": 0, "end_ms": 100}
        document = render_ttml([[word]])
        assert span_texts(document) == [f"a{raw}b"], repr(raw)

    for raw in ["\t", "\n", "\r"]:
        text = f"x{raw}y"
        tokens = text.split()
        words = [
            {"word": token, "start_ms": i * 100, "end_ms": i * 100 + 80}
            for i, token in enumerate(tokens)
        ]
        lines = group_by_source_lines(words, text, [{"index": 0, "text": text}])
        assert lines is not None
        root = ET.fromstring(render_ttml(lines))  # noqa: S314
        paragraphs = root.findall(f".//{TTML_NS}p")
        assert paragraphs[0].attrib["data-source-text"] == text, repr(raw)


#: XML-1.0-illegal characters including lone surrogates, for the typed
#: rejection semantics chosen above.
ILLEGAL_TYPED_CHARS = ILLEGAL_XML_CHARS + ["\x02", "\x0e", "\ud800", "\udfff"]


def test_illegal_xml_characters_raise_typed_rejection_in_word_text():
    for raw in ILLEGAL_TYPED_CHARS:
        word = {"word": f"a{raw}b", "start_ms": 0, "end_ms": 100}
        with pytest.raises(IllegalXmlCharacterError) as caught:
            render_ttml([[word]])
        assert isinstance(caught.value, ValueError)  # typed, catchable safely
        assert caught.value.code_point == ord(raw)
        assert f"U+{ord(raw):04X}" in str(caught.value)
        assert raw not in str(caught.value)  # never echo lyric content


def test_illegal_xml_characters_raise_typed_rejection_in_source_attributes():
    text = f"x{ILLEGAL_TYPED_CHARS[0]}y"
    tokens = ["xy"]
    words = [
        {"word": token, "start_ms": i * 100, "end_ms": i * 100 + 80}
        for i, token in enumerate(tokens)
    ]
    lines = group_by_source_lines(words, text, [{"index": 0, "text": text}])
    assert lines is not None
    with pytest.raises(IllegalXmlCharacterError) as caught:
        render_ttml(lines)
    assert caught.value.location == "source text"


def test_illegal_xml_character_rejection_emits_no_document():
    word = {"word": "ok\x00bad", "start_ms": 0, "end_ms": 100}
    with pytest.raises(IllegalXmlCharacterError):
        render_ttml([[word]])
    # A clean document still renders normally after a rejection.
    document = render_ttml([[{"word": "ok", "start_ms": 0, "end_ms": 100}]])
    assert span_texts(document) == ["ok"]


@pytest.mark.parametrize("seed", SEEDS)
def test_cr_crlf_mixtures_round_trip_exactly_in_text(seed):
    rng = random.Random(seed)
    raws = ["\r", "\r\n", "\n\r", "\r\r\n", "\n", "\t"]
    for _case in range(20):
        raw = "".join(rng.choice(raws) for _ in range(rng.randint(1, 3)))
        text = f"a{raw}b"
        document = render_ttml([[{"word": text, "start_ms": 0, "end_ms": 100}]])
        assert span_texts(document) == [text], repr(raw)


@pytest.mark.parametrize("seed", SEEDS)
def test_attribute_whitespace_mixtures_round_trip_exactly(seed):
    rng = random.Random(seed)
    raws = ["\t", "\n", "\r", "\r\n", " "]
    for _case in range(20):
        raw = "".join(rng.choice(raws) for _ in range(rng.randint(1, 3)))
        text = f"x{raw}y"
        words = [
            {"word": token, "start_ms": i * 100, "end_ms": i * 100 + 80}
            for i, token in enumerate(text.split())
        ]
        lines = group_by_source_lines(words, text, [{"index": 0, "text": text}])
        assert lines is not None
        root = ET.fromstring(render_ttml(lines))  # noqa: S314
        paragraphs = root.findall(f".//{TTML_NS}p")
        assert paragraphs[0].attrib["data-source-text"] == text, repr(raw)


def test_normalized_characters_are_emitted_as_character_references():
    # The round-trip above must come from character references (which XML
    # parsing preserves), not raw characters (which it rewrites).
    document = render_ttml([[{"word": "a\rb", "start_ms": 0, "end_ms": 100}]])
    assert "&#13;" in document and "a\rb" not in document
    text = "x\ty"
    words = [
        {"word": token, "start_ms": i * 100, "end_ms": i * 100 + 80}
        for i, token in enumerate(text.split())
    ]
    lines = group_by_source_lines(words, text, [{"index": 0, "text": text}])
    assert lines is not None
    document = render_ttml(lines)
    assert "&#9;" in document and "x\ty" not in document
