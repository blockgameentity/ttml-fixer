from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "catalog.json"


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"catalog must be an object: {path}")
    return payload


def load_catalog(path: Path = CATALOG) -> dict[str, Any]:
    return _load_json(path)


def catalog_ids(path: Path = CATALOG) -> list[str]:
    return [str(entry["id"]) for entry in load_catalog(path).get("entries", [])]


def validate_catalog(path: Path = CATALOG) -> list[str]:
    errors: list[str] = []
    payload = load_catalog(path)
    if payload.get("schema_version") != "evidence-v1":
        errors.append("catalog schema_version must be evidence-v1")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        return errors + ["catalog entries must be a non-empty list"]
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        prefix = f"entries[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix} must be an object")
            continue
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not entry_id:
            errors.append(f"{prefix} missing id")
        elif entry_id in seen:
            errors.append(f"duplicate evidence id: {entry_id}")
        else:
            seen.add(entry_id)
        if not isinstance(entry.get("title"), str) or not entry["title"]:
            errors.append(f"{prefix} missing title")
        urls = entry.get("urls")
        if not isinstance(urls, list):
            errors.append(f"{prefix} urls must be a list")
        else:
            for url in urls:
                parsed = urlparse(str(url))
                if parsed.scheme != "https" or not parsed.netloc:
                    errors.append(f"{prefix} contains non-HTTPS URL: {url}")
        if not isinstance(entry.get("claim"), str) or not entry["claim"]:
            errors.append(f"{prefix} missing claim")
        if entry.get("scope") not in {
            "repository_observation",
            "reported_public_source",
            "public_provider_documentation",
            "public_platform_policy",
        }:
            errors.append(f"{prefix} has invalid scope")
    return errors


def assert_valid_catalog(path: Path = CATALOG) -> None:
    errors = validate_catalog(path)
    if errors:
        raise ValueError("invalid evidence catalog: " + "; ".join(errors))
