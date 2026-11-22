from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_v2.evidence.catalog import catalog_ids, load_catalog, validate_catalog

ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "datasets"
REGISTRY = ROOT / "registry.json"
REGISTRY_METADATA = ROOT / "registry_metadata.json"
SCHEMA = ROOT / "schemas" / "benchmark_dataset.schema.json"

REQUIRED_MANIFEST_KEYS = {
    "id", "name", "version", "tier", "status", "recommended_use", "data_role",
    "rights", "sources", "evidence_ids", "annotations", "annotation_contract",
    "splits", "ingestion", "prohibited_actions",
}
RIGHTS_POLICIES = {"metadata_only", "user_provided_credentials", "public_metadata_no_media", "rights_cleared_only"}


@dataclass(frozen=True)
class BenchmarkDataset:
    """Rights-aware metadata for a benchmark dataset.

    This loader intentionally returns metadata only. It never downloads audio,
    lyrics, annotations, or restricted archives.
    """

    id: str
    manifest: dict[str, Any]

    @property
    def download_policy(self) -> str:
        return str(self.manifest["rights"]["download_policy"])

    @property
    def allows_bundled_media(self) -> bool:
        rights = self.manifest["rights"]
        return rights["redistributable_audio"] == "yes" and rights["redistributable_lyrics"] == "yes"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def registry_ids(root: Path = ROOT) -> list[str]:
    ids = _load_json(root / "registry.json")
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise ValueError("registry.json must contain a list of string dataset ids")
    if len(ids) != len(set(ids)):
        raise ValueError("registry.json contains duplicate dataset ids")
    return list(ids)


def registry_metadata(root: Path = ROOT) -> dict[str, Any]:
    return dict(_load_json(root / "registry_metadata.json"))


def validate_manifest(manifest: dict[str, Any], *, evidence: set[str] | None = None) -> list[str]:
    errors: list[str] = []
    missing = REQUIRED_MANIFEST_KEYS - manifest.keys()
    errors.extend(f"missing manifest field: {key}" for key in sorted(missing))
    rights = manifest.get("rights")
    if not isinstance(rights, dict):
        errors.append("rights must be an object")
    else:
        for key in ("license_summary", "commercial_use", "redistributable_audio", "redistributable_lyrics", "requires_per_item_license", "download_policy"):
            if key not in rights:
                errors.append(f"rights missing field: {key}")
        if rights.get("download_policy") not in RIGHTS_POLICIES:
            errors.append("rights.download_policy is invalid")
        if rights.get("download_policy") == "public_metadata_no_media" and rights.get("redistributable_audio") == "yes":
            errors.append("public_metadata_no_media cannot claim redistributable audio")
    evidence_ids = manifest.get("evidence_ids")
    if not isinstance(evidence_ids, list) or not evidence_ids:
        errors.append("evidence_ids must be a non-empty list")
    elif evidence is not None:
        errors.extend(f"unknown evidence id: {item}" for item in evidence_ids if item not in evidence)
    annotation_contract = manifest.get("annotation_contract")
    if not isinstance(annotation_contract, dict) or annotation_contract.get("schema_version") != "annotation-v1":
        errors.append("annotation_contract must use annotation-v1")
    ingestion = manifest.get("ingestion")
    if not isinstance(ingestion, dict):
        errors.append("ingestion must be an object")
    else:
        if ingestion.get("manifest_format") != "ingestion-v1":
            errors.append("ingestion.manifest_format must be ingestion-v1")
        if not ingestion.get("required_local_files"):
            errors.append("ingestion.required_local_files must be non-empty")
        if not ingestion.get("hash_fields"):
            errors.append("ingestion.hash_fields must be non-empty")
    if not isinstance(manifest.get("prohibited_actions"), list) or not manifest["prohibited_actions"]:
        errors.append("prohibited_actions must be non-empty")
    return errors


def validate_registry(root: Path = ROOT) -> list[str]:
    errors = validate_catalog(root.parent / "evidence" / "catalog.json")
    catalog = set(catalog_ids(root.parent / "evidence" / "catalog.json"))
    ids = registry_ids(root)
    metadata = registry_metadata(root)
    required = metadata.get("required_dataset_ids", [])
    errors.extend(f"required dataset missing from registry: { dataset_id }" for dataset_id in set(required) - set(ids))
    dataset_dir = root / "datasets"
    manifest_ids = {path.stem for path in dataset_dir.glob("*.json")}
    errors.extend(f"registry id has no manifest: {dataset_id}" for dataset_id in set(ids) - manifest_ids)
    errors.extend(f"orphan dataset manifest not in registry: {dataset_id}" for dataset_id in manifest_ids - set(ids))
    for dataset_id in ids:
        path = dataset_dir / f"{dataset_id}.json"
        if not path.exists():
            continue
        try:
            manifest = _load_json(path)
        except Exception as exc:
            errors.append(f"{dataset_id} is not valid JSON: {exc}")
            continue
        if manifest.get("id") != dataset_id:
            errors.append(f"manifest id mismatch for {dataset_id}: {manifest.get('id')}")
        errors.extend(f"{dataset_id}: {error}" for error in validate_manifest(manifest, evidence=catalog))
        for source in manifest.get("sources", []):
            source_url = source.get("url") if isinstance(source, dict) else None
            if source_url and not any(source_url in entry.get("urls", []) for entry in load_catalog(root.parent / "evidence" / "catalog.json")["entries"]):
                errors.append(f"{dataset_id}: source URL is absent from evidence catalog: {source_url}")
    return errors


def assert_valid_registry(root: Path = ROOT) -> None:
    errors = validate_registry(root)
    if errors:
        raise ValueError("invalid benchmark registry: " + "; ".join(errors))


def load_dataset(dataset_id: str, root: Path = ROOT) -> BenchmarkDataset:
    assert_valid_registry(root)
    if dataset_id not in registry_ids(root):
        raise KeyError(f"Unknown benchmark dataset id: {dataset_id}")
    manifest = _load_json(root / "datasets" / f"{dataset_id}.json")
    if manifest.get("id") != dataset_id:
        raise ValueError(f"Manifest id mismatch for {dataset_id}: {manifest.get('id')}")
    return BenchmarkDataset(id=dataset_id, manifest=manifest)


def load_registry(root: Path = ROOT) -> list[BenchmarkDataset]:
    assert_valid_registry(root)
    return [load_dataset(dataset_id, root=root) for dataset_id in registry_ids(root)]


def schema(root: Path = ROOT) -> dict[str, Any]:
    return dict(_load_json(root / "schemas" / "benchmark_dataset.schema.json"))
