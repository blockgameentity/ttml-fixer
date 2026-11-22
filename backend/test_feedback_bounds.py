"""Feedback retention and payload bounds are deterministic and local."""

from __future__ import annotations

import pytest

from ttml_fixer.services import feedback


def test_feedback_payload_bounds_and_memory_retention(monkeypatch):
    monkeypatch.delenv("TTML_FIXER_FEEDBACK_PATH", raising=False)
    feedback.clear_memory_feedback()

    with pytest.raises(feedback.FeedbackPayloadError):
        feedback.record_feedback({"opted_in": True, "text": "x" * 20_000})
    with pytest.raises(feedback.FeedbackPayloadError):
        feedback.record_feedback({"opted_in": True, "value": float("nan")})

    nested: object = 0
    for _ in range(4):
        nested = [nested] * feedback.MAX_FEEDBACK_ITEMS
    with pytest.raises(feedback.FeedbackPayloadError, match="too many values"):
        feedback.record_feedback({"opted_in": True, "nested": nested})

    for index in range(feedback.MAX_MEMORY_FEEDBACK_RECORDS + 3):
        feedback.record_feedback({"opted_in": True, "event": index})
    assert feedback.feedback_count() == feedback.MAX_MEMORY_FEEDBACK_RECORDS


def test_feedback_file_storage_stops_at_configured_capacity(tmp_path, monkeypatch):
    target = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("TTML_FIXER_FEEDBACK_PATH", str(target))
    monkeypatch.setattr(feedback, "MAX_FEEDBACK_FILE_BYTES", 100)
    feedback.clear_memory_feedback()

    while True:
        try:
            feedback.record_feedback({"opted_in": True, "event": "x"})
        except feedback.FeedbackCapacityError:
            break
    assert target.stat().st_size <= 100
    assert feedback.feedback_count() == 0
