"""Tests for process-wide model residency and release ownership."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

from ttml_fixer.services import pipeline


def _singleton(unload: Mock):
    return SimpleNamespace(_loaded=True, unload=unload)


def test_resident_policy_keeps_pipeline_singletons_loaded(monkeypatch):
    unloads = {name: Mock() for name in ("transcriber", "aligner")}
    monkeypatch.setattr(
        pipeline,
        "keep_models_loaded",
        lambda: True,
    )
    monkeypatch.setattr(
        pipeline,
        "_model_holders",
        {name: {"job-1"} for name in unloads},
    )

    from ttml_fixer.services import aligner, transcriber

    monkeypatch.setattr(aligner, "_aligner", _singleton(unloads["aligner"]))
    monkeypatch.setattr(transcriber, "_transcriber", _singleton(unloads["transcriber"]))

    pipeline.release_stage_models(keep=(), job_id="job-1")

    for unload in unloads.values():
        unload.assert_not_called()
    assert all(not holders for holders in pipeline._model_holders.values())


def test_disabled_resident_policy_still_releases_owned_models(monkeypatch):
    unloads = {name: Mock() for name in ("transcriber", "aligner")}
    monkeypatch.setattr(
        pipeline,
        "keep_models_loaded",
        lambda: False,
    )
    monkeypatch.setattr(
        pipeline,
        "_model_holders",
        {name: {"job-1"} for name in unloads},
    )

    from ttml_fixer.services import aligner, transcriber

    monkeypatch.setattr(aligner, "_aligner", _singleton(unloads["aligner"]))
    monkeypatch.setattr(transcriber, "_transcriber", _singleton(unloads["transcriber"]))

    pipeline.release_stage_models(keep=(), job_id="job-1")

    for unload in unloads.values():
        unload.assert_called_once_with()
    assert all(not holders for holders in pipeline._model_holders.values())


def test_release_keeps_model_reserved_by_another_job(monkeypatch):
    unload = Mock()
    monkeypatch.setattr(pipeline, "keep_models_loaded", lambda: False)
    monkeypatch.setattr(
        pipeline,
        "_model_holders",
        {name: set() for name in ("transcriber", "aligner", "separator", "ctc")},
    )

    from ttml_fixer.services import aligner

    monkeypatch.setattr(aligner, "_aligner", _singleton(unload))
    pipeline._claim_loaded("job-a", ["aligner"])
    pipeline._claim_loaded("job-b", ["aligner"])

    pipeline.release_stage_models(keep=(), job_id="job-a")

    unload.assert_not_called()
    assert pipeline._model_holders["aligner"] == {"job-b"}
