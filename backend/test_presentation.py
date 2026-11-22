"""Focused presentation/active-learning invariants.

These tests intentionally avoid loading any aligner or provider implementation.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from ttml_fixer.services.feedback import clear_memory_feedback, feedback_count, record_feedback
from ttml_fixer.services.formatter import group_by_source_lines, render_ttml


def test_source_line_mapping_keeps_original_indices_without_mutating_words():
    words = [
        {"word": "hello", "start_ms": 4, "end_ms": 20},
        {"word": "world", "start_ms": 30, "end_ms": 50},
    ]
    lines = group_by_source_lines(
        words,
        "hello\n\nworld",
        [{"index": 2, "text": "hello"}, {"index": 5, "text": "world"}],
    )

    assert lines is not None
    assert [line[0]["source_line_index"] for line in lines] == [2, 5]
    assert "source_line_index" not in words[0]


def test_render_ttml_has_actionable_source_attrs_and_safe_intervals():
    lines = group_by_source_lines(
        [
            {"word": "<hello>", "start_ms": -10, "end_ms": -4},
            {"word": "world", "start_ms": 12, "end_ms": 8},
        ],
        "<hello>\nworld",
        [{"index": 7, "text": "<hello>"}, {"index": 8, "text": "world"}],
    )
    assert lines is not None
    document = render_ttml(lines)
    root = ET.fromstring(document)
    paragraphs = root.findall(".//{http://www.w3.org/ns/ttml}p")
    assert [p.attrib["data-source-line"] for p in paragraphs] == ["7", "8"]
    assert paragraphs[0].attrib["data-source-text"] == "<hello>"
    spans = root.findall(".//{http://www.w3.org/ns/ttml}span")
    assert spans[0].attrib["begin"] == "0ms"
    assert spans[0].attrib["end"] == "1ms"
    assert spans[1].attrib["end"] == "13ms"


def test_feedback_storage_requires_calling_code_to_supply_opt_in():
    clear_memory_feedback()
    assert feedback_count() == 0
    record_feedback({"opted_in": True, "event": "presentation_correction"})
    assert feedback_count() == 1
