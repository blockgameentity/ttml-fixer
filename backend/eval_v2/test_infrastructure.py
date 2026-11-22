from __future__ import annotations

from pathlib import Path

from eval_v2.contracts import (
    manifest_lock,
    validate_annotation,
    validate_ingestion_manifest,
)
from eval_v2.environment import capture_environment
from eval_v2.evidence.catalog import catalog_ids, validate_catalog
from eval_v2.manifests.registry import load_registry, validate_registry


def test_evidence_catalog_and_registry_are_complete() -> None:
    assert validate_catalog() == []
    assert validate_registry() == []
    assert len(catalog_ids()) >= 20
    datasets = load_registry()
    assert {dataset.id for dataset in datasets} == {
        "jamendolyrics_multilang",
        "jamendolyrics_plus_plus",
        "dali_v2",
        "dali_ground_truth_subset",
        "gtsinger",
        "italian_arias",
        "musdb_alt",
        "jam_alt",
    }
    assert all(not dataset.allows_bundled_media for dataset in datasets)


def test_annotation_contract_covers_sung_unsung_and_layer_metadata() -> None:
    annotation = {
        "schema_version": "annotation-v1",
        "track_id": "track-1",
        "recording": {"source_item_id": "item-1", "audio_sha256": "sha256:audio", "duration_ms": 1000},
        "tokens": [
            {"index": 0, "display_text": "hello", "state": "sung", "layer": "lead", "start_ms": 100, "end_ms": 300},
            {"index": 1, "display_text": "(echo)", "state": "unsung", "layer": "backing", "start_ms": None, "end_ms": None},
        ],
        "lines": [{"index": 0, "token_indices": [0, 1], "start_ms": 100, "end_ms": 300}],
        "sections": [],
        "annotators": [{"id_hash": "sha256:annotator", "version": "guide-v1", "adjudicated": True}],
    }
    assert validate_annotation(annotation) == []
    annotation["tokens"][0]["end_ms"] = 50
    assert any("end_ms must be at least start_ms" in error for error in validate_annotation(annotation))


def test_ingestion_contract_rejects_unapproved_training_and_accepts_hash_only_record() -> None:
    record = {
        "schema_version": "ingestion-v1",
        "dataset_id": "jamendo",
        "dataset_version": "release-1",
        "source_revision": "git:abc123",
        "manifest_hash": "sha256:manifest",
        "track_id": "track-1",
        "split": "dev",
        "rights": {"license_id": "cc-by-item", "review_status": "approved", "use": "gold_evaluation"},
        "audio": {"sha256": "sha256:audio", "duration_ms": 1000, "local_uri": "file:///private/audio.wav"},
        "annotation": {"sha256": "sha256:annotation", "schema_version": "annotation-v1"},
    }
    payload = {"schema_version": "ingestion-v1", "records": [record]}
    assert validate_ingestion_manifest(payload) == []
    record["rights"] = {"license_id": "unknown", "review_status": "pending", "use": "training"}
    assert any("unapproved rights" in error for error in validate_ingestion_manifest(payload))


def test_manifest_lock_and_environment_capture_are_reproducible(monkeypatch) -> None:
    monkeypatch.setenv("TTML_FIXER_MODEL_REPO", "org/model")
    monkeypatch.setenv("TTML_FIXER_MODEL_REVISION", "rev-1")
    monkeypatch.setenv("TTML_FIXER_MODEL_FILE_HASH", "sha256:model")
    monkeypatch.setenv("TTML_FIXER_SEED", "7")
    manifest = {"id": "fixture", "version": "v1", "tracks": []}
    first = manifest_lock(manifest, [])
    second = manifest_lock(manifest, [])
    assert first == second
    assert first["manifest_hash"].startswith("sha256:")
    environment = capture_environment(Path.cwd())
    assert environment["git"]["dirty_diff_hash"]
    assert environment["deterministic"]["seed"] == "7"
    assert environment["models"]["primary"] == {
        "repository": "org/model",
        "revision": "rev-1",
        "file_hash": "sha256:model",
    }

