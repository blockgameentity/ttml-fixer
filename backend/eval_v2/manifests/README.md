# Benchmark data registry

Rights-aware, machine-readable manifests for the public real-singing benchmark tier in `PLAN_IMPROVE_ACCURACY.md`.

This directory is metadata only. It must not contain downloaded audio, lyric text, restricted archives, or provider credentials. Dataset manifests describe what can be evaluated, what must be pinned during ingestion, and which rights checks are required before any local media is used.

## Files

- `registry.json` lists dataset ids included in the benchmark registry.
- `registry_metadata.json` declares the required plan datasets and completeness policy.
- `datasets/*.json` contains one manifest per dataset.
- `schemas/benchmark_dataset.schema.json` defines the manifest contract.
- `registry.py` loads metadata only and intentionally has no network or download behavior.
- `tests/test_registry.py` validates registry consistency and schema-relevant constraints.
- `../evidence/catalog.json` records repository observations and public references used by the plan.
- `../contracts.py` validates local ingestion locks and annotation records without reading media.

## Rights policy

All manifests must include:

1. a license summary and source URL when known,
2. whether audio and lyrics are redistributable,
3. whether per-item license review is required,
4. an explicit `download_policy`, and
5. prohibited actions that prevent committing copyrighted or restricted media.

They must also declare a `data_role`, `evidence_ids`, `annotation_contract` (`annotation-v1`),
and `ingestion` (`ingestion-v1`). Every source URL must occur in the evidence catalog.

For datasets with non-commercial, per-song, unknown, or mixed rights, use `metadata_only`, `public_metadata_no_media`, or `user_provided_credentials`. Do not add code here that downloads restricted media or lyrics.

## Adding a dataset

1. Add `datasets/<id>.json` using the schema.
2. Add `<id>` to `registry.json`.
3. Run `uv run pytest backend/eval_v2/test_infrastructure.py backend/eval_v2/manifests/tests/test_registry.py -q`.
4. Keep all local media paths, credentials, and hashes out of Git unless they are rights-cleared fixtures.

## Local ingestion contract

An ingestion record stores only dataset and source revisions, SHA-256 hashes, split,
rights review status, duration, and an optional local URI. It does not download or
copy audio. Annotation records use pseudonymous annotator hashes and distinguish
`sung`, `probably_sung`, `uncertain`, `unsung`, `provider_only`, and `asr_only` tokens.
Sung tokens require acoustic start/end boundaries; restricted or unapproved records
cannot be promoted to gold evaluation or training.

## Reproducibility metadata

`eval_v2.run` records a deterministic manifest lock plus git SHA, dirty diff hash,
all `TTML_FIXER_*` variables, package versions, runtime/CUDA information, model
repository/revision/file-hash declarations, seed settings, and command arguments.
Set model identity fields through `TTML_FIXER_MODEL_*`,
`TTML_FIXER_SEPARATOR_MODEL_*`, `TTML_FIXER_TOKENIZER_*`, and
`TTML_FIXER_PRONUNCIATION_*` environment variables when running a benchmark.
