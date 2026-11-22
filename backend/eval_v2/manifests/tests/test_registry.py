from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent.parent))

from eval_v2.manifests.registry import load_registry, registry_ids


def test_registry_entries_have_metadata_manifests() -> None:
    datasets = load_registry(ROOT)
    assert [dataset.id for dataset in datasets] == registry_ids(ROOT)
    assert datasets
    for dataset in datasets:
        assert dataset.manifest["rights"]["download_policy"] in {
            "metadata_only",
            "public_metadata_no_media",
            "user_provided_credentials",
            "rights_cleared_only",
        }
        assert dataset.manifest["prohibited_actions"]
        assert not list((ROOT / "datasets").glob(f"{dataset.id}.*.wav"))


def test_registry_files_are_json_objects() -> None:
    for dataset_id in registry_ids(ROOT):
        path = ROOT / "datasets" / f"{dataset_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["id"] == dataset_id
        assert payload["sources"]
        assert payload["annotations"]["fields"]
