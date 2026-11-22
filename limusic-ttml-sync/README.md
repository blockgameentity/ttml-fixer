# limusic-ttml-sync

Word-level TTML pipeline integration for [limusic](https://github.com/SimoHypers/limusic)
(a Rust/Tauri YouTube Music player), maintained as a **single-script overlay** on a
pinned upstream revision — no fork to babysit.

```bash
cd limusic-ttml-sync
go run ./cmd/limusic-ttml-sync all      # pull → deps → apply → verify
cd limusic-src/ui && bun run dev        # or: cargo tauri dev / cargo tauri build
```

limusic ships fast; when upstream moves, re-run `all`. Either it applies cleanly and
compiles (deterministic), or the tool exits non-zero with a drift report naming the
exact anchor that moved (`limusic-ttml-apply-report.json`). Nothing is ever patched
on a best-guess.

## What the integration does

- **Lyrics provider** — a new `ttmlfixer` entry in limusic's provider list (the same
  list you can reorder/disable in Settings → Lyrics Sources). It serves word-timed
  results the local TTML Fixer pipeline produced, keyed by YouTube video id.
- **Auto-sync (including refinement)** — after every lyrics lookup, a background job
  starts when the song's lyrics are missing (transcribe), plain (align), or only
  line-timed (refine to word-level). Word-timed lyrics and manually picked sources
  are never touched. Results land in limusic's lyrics cache and the UI re-renders.
- **Settings panel** — a "TTML Fixer" section right after Lyrics Sources: backend
  URL, auto-sync switch, refine-line-lyrics switch, backend/model/job status, and a
  "Run for this song" button.

Pipeline tuning knobs (demucs, MMS cross-check, formatter mode) stay on the backend
(`TTML_FIXER_*` env vars); they are not duplicated in the UI.

## Layout

| Path | What it is |
|---|---|
| `cmd/limusic-ttml-sync/` | Go CLI: `pull`, `deps`, `apply`, `verify`, `status`, `all` |
| `internal/apply/` | Deterministic overlay engine (anchor-checked ops, drift reports) |
| `overlay/crates/ttmlfixer/` | Self-contained Rust crate: backend client, TTML parser, lyrics conversion, auto-sync policy (unit-tested standalone) |
| `overlay/src-tauri/src/ttml_fixer.rs` | limusic glue: provider arm, background jobs, `ttml_fixer_*` commands |
| `overlay/ui/src/lib/…` | `ttmlfixer.ts` (invoke wrappers + event watcher) and `TtmlFixerSettings.svelte` |
| `patches/manifest.json` | The pinned upstream SHA + every hook op with its exact anchor and idempotency marker |

The overlay is **additive**; the hooks are the entire surface touching upstream
files (a `mod` line, one match arm, one list entry, one settings section, one
event watcher). Anchors must match exactly once — an anchor that vanished or
duplicated is reported as drift, never patched around.

## Commands

```bash
go run ./cmd/limusic-ttml-sync pull     # clone/update limusic-src at the pinned SHA
go run ./cmd/limusic-ttml-sync deps     # fetch the pinned Windows libmpv DLL (SHA-256 verified)
go run ./cmd/limusic-ttml-sync apply    # copy overlay + apply hooks (-check = dry run)
go run ./cmd/limusic-ttml-sync verify   # markers + cargo test + cargo check + bun run check
go run ./cmd/limusic-ttml-sync all      # everything above, in order
go run ./cmd/limusic-ttml-sync status   # checkout revision + per-op marker state
```

`verify` gates on: every hook applied, the overlay present, `cargo test -p
ttmlfixer`, `cargo check --workspace` (the whole limusic app compiles with the
integration), and `bun install` + `bun run check` (svelte-check) in `ui/`. Use
`-fast` to skip the heavy compile/check steps. Every command writes a machine-readable
`*-report.json` (gitignored; never commit it).

## Backend contract

The integration talks to the TTML Fixer FastAPI backend (`backend/` in the parent
repo):

| Endpoint | Use |
|---|---|
| `POST /api/sync-from-search` | Start a pipeline job (title/artist/album/duration + optional lyrics or line timings) |
| `GET /api/status/{job_id}` | Poll a job to completion |
| `GET /api/result-by-recording/{id}` | Fast path: latest completed result for a video id (or its in-flight job) |
| `GET /health`, `GET /api/models/status` | Settings panel status |

The YouTube video id travels as `track_context.providerRecordingId`, which also
makes the result durably cacheable and deduplicates concurrent jobs per song.

**Backend URL default is the local service**: both profiles default to the
loopback service (`http://127.0.0.1:8000`, i.e. `uv run uvicorn
ttml_fixer.main:app` in `backend/`). The limusic setting `ttml_fixer_backend`
overrides it; point it at a remote deployment deliberately.

A backend running with `TTML_FIXER_PUBLIC_INSTANCE=true` requires a bearer
token. Set it in `ttml_fixer_token`; it is sent as `Authorization: Bearer …`
and is empty (no header) for a local backend.

Settings keys (limusic's settings store): `ttml_fixer_backend` (URL),
`ttml_fixer_token` (public-mode bearer token), `ttml_fixer_auto` (`off` /
`missing` / `full`; `full` also refines line-level lyrics).

## Updating the pin

1. Bump `pin` in `patches/manifest.json` (optionally `windowsDeps` per upstream's
   `windows-release.yml`).
2. `go run ./cmd/limusic-ttml-sync all`.
3. If `apply` reports drift: the report names the file/op/anchor that moved.
   Update that anchor (and the op text if upstream restructured), re-run. The
   overlay itself almost never needs changes — it is additive.

## Building the app on Windows

`deps` fetches the pinned `libmpv-2.dll` (upstream gitignore: "libmpv is fetched
at build time") so `cargo check` works out of the box. For a full `cargo tauri
build` you additionally need the MSVC import library and headers per limusic's
own `docs/BUILD-PLATFORMS.md`.

## Tests

```bash
go test ./...                                              # overlay engine
cargo test --manifest-path overlay/crates/ttmlfixer/Cargo.toml   # crate (standalone)
cd ../backend && uv run pytest test_recording_lookup.py test_result_cache.py
```

## Never commit

The `limusic-src/` checkout, `*-report.json` reports, and the fetched `libmpv-2.dll`
are gitignored. Only `cmd/`, `internal/`, `overlay/`, `patches/`, and this README
belong in git.
