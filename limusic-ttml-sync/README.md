# limusic-ttml-sync

Word-level TTML pipeline integration for [limusic](https://github.com/SimoHypers/limusic)
(a Rust/Tauri YouTube Music player), maintained as a **single-script overlay** on a
pinned upstream revision — no fork to babysit.

```bash
cd limusic-ttml-sync
go run ./cmd/limusic-ttml-sync all      # pull → deps → apply → verify
cd limusic-src && cargo tauri dev       # or: cargo tauri build
```

**NixOS / Nix users** don't need any of that: the repository flake builds the patched
limusic and ships a module. See [Nix](#nix-nixos).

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
  are never touched. Results land in limusic's lyrics cache and every lyrics view
  re-renders through limusic's own `lyrics-updated` event.
- **Settings panel** — a "TTML Fixer" section before Karaoke, in limusic's own card
  styling: backend URL, auto-sync switch, refine-line-lyrics switch,
  backend/model/job status, and a "Run for this song" button.

Safety rules the glue enforces (and unit-tests where they are pure logic):

- A source picked or nudged by hand is **never replaced**. The cache row is re-read
  when a job finishes, because the user can act during the minutes a job runs.
  An automatic job also yields to word-timed lyrics that arrived meanwhile; only a
  manual "Run for this song" may replace those.
- **One job per song**, and after a failure automatic retries for that song wait
  10 minutes (a manual run is never held back). A dead backend is not hammered on
  every song change.
- Switching the **TTML Fixer** source off in Settings → Lyrics Sources also switches
  auto-sync off for that user.
- Requests from the source picker (a preview, or a title typed there) and local files
  never start a job.
- A **music video paired with a song** shows the song's lyrics moved onto the video's
  timing, so a job keyed by the video id would be wasted; those are skipped (and
  "Run for this song" says so). Play the song version to sync it.

Pipeline tuning knobs (demucs, MMS cross-check, formatter mode) stay on the backend
(`TTML_FIXER_*` env vars); they are not duplicated in the UI.

## Layout

| Path | What it is |
|---|---|
| `cmd/limusic-ttml-sync/` | Go CLI: `pull`, `deps`, `apply`, `verify`, `status`, `all` |
| `internal/apply/` | Deterministic overlay engine (anchor-checked ops, drift reports) |
| `overlay/crates/ttmlfixer/` | Self-contained Rust crate: backend client, TTML parser, lyrics conversion, auto-sync policy, job tracker (unit-tested standalone) |
| `overlay/src-tauri/src/ttml_fixer.rs` | limusic glue: provider arm, background jobs, `ttml_fixer_*` commands |
| `overlay/ui/src/lib/…` | `ttmlfixer.ts` (invoke wrappers) and `TtmlFixerSettings.svelte` |
| `nix/` | `package.nix` (limusic built with the integration) and `hashes.json` (source/cargo/pnpm hashes for the pin); wired up by the repo's root `flake.nix` |
| `patches/manifest.json` | The pinned upstream SHA + every hook op with its exact anchor and idempotency marker |

The overlay is **additive**; the hooks are the entire surface touching upstream
files (a `mod` line, the provider arm/list/name, one settings section, the
`get_lyrics` policy call, a Lyrics Sources badge and blurb, and the two `Cargo.lock`
entries for the new crate). Anchors must match exactly once — an anchor that vanished
or duplicated is reported as drift, never patched around. Idempotency markers must
not appear in the *pristine* upstream file either, or an op would be reported
"already applied" without ever applying (this really happened once: upstream grew
its own `PROVIDERS: [&str; 9]`); `apply` and `verify` check this against
`git show <pin>:<file>`.

## Commands

```bash
go run ./cmd/limusic-ttml-sync pull     # clone/update limusic-src at the pinned SHA
go run ./cmd/limusic-ttml-sync deps     # fetch the pinned Windows libmpv DLL (SHA-256 verified)
go run ./cmd/limusic-ttml-sync apply    # copy overlay + apply hooks (-check = dry run)
go run ./cmd/limusic-ttml-sync verify   # markers + cargo test + cargo check + pnpm check/test
go run ./cmd/limusic-ttml-sync all      # everything above, in order
go run ./cmd/limusic-ttml-sync status   # checkout revision + per-op marker state
```

`verify` gates on: every hook applied, the overlay present, `cargo test -p
ttmlfixer`, `cargo check --workspace --locked` (the whole limusic app compiles with the
integration and the `Cargo.lock` hook is current), and `pnpm install --frozen-lockfile`,
`pnpm run check` (svelte-check) and `pnpm run test` (upstream's self-checks) in `ui/`
(`bun` is used only when `pnpm` is not installed). Use
`-fast` to skip the heavy compile/check steps. On NixOS run it inside limusic's own
dev shell: `nix develop path:$PWD/limusic-src -c go run ./cmd/limusic-ttml-sync verify`
after `pull`/`apply` (it provides the C toolchain, GTK/WebKit and libmpv). Every command writes a machine-readable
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
   overlay itself almost never needs changes — it is additive. Read upstream's
   `lyrics.rs` header and `git log <old-pin>..<new-pin> -- src-tauri/src/lyrics.rs`
   too: a change in the provider chain, the `Lyrics` JSON shape, the cache
   (`cached_or_fetched`, `refresh_stale`) or the `lyrics-updated` event can break the
   integration without moving a single anchor.
4. The `Cargo.lock` hook pins `reqwest 0.12.28` as the disambiguated name; if upstream
   bumps or duplicates reqwest, `cargo check --locked` fails — adjust that op.
5. Nix: set `version` and the three hashes in `nix/hashes.json` (see below) and
   `nix build .#limusic-ttml`.

## Nix / NixOS

The repo flake builds limusic **from source** with the integration applied: the pinned
upstream revision is fetched, then the same Go tool (`apply`) copies the overlay and
runs the anchor-checked hooks inside a derivation — one source of truth for the CLI
and for Nix. Drift fails the build with the report.

```nix
inputs.ttml.url = "github:blockgameentity/ttml-fixer";

# in a NixOS configuration
imports = [ inputs.ttml.nixosModules.limusic ];
programs.limusic.enable = true;           # installs limusic-app with TTML Fixer lyrics
# programs.limusic.package = ...;          # override the build
```

Or without the module: `inputs.ttml.packages.${system}.limusic-ttml`, or the overlay
`inputs.ttml.overlays.limusic` (adds `pkgs.limusic-ttml`). Try it without installing:
`nix run github:blockgameentity/ttml-fixer#limusic-ttml`.

| Output | What |
|---|---|
| `packages.<system>.limusic-ttml` | the patched app (`limusic-app`) |
| `packages.<system>.limusic-ttml-src` | the patched source tree (`nix build .#limusic-ttml-src`) |
| `packages.<system>.limusic-ttml-sync` | the CLI |
| `checks.<system>.limusic-ttml-patch` | compile-free drift check against the pinned rev |
| `nixosModules.limusic` | `programs.limusic.{enable,package}` |
| `overlays.limusic` | `pkgs.limusic-ttml` |

The app talks to your backend at the URL set in its Settings → TTML Fixer (default
`http://127.0.0.1:8000`, which is where the `services.ttmlFixer` module of the same
flake listens by default). Because the Linux build is not an AppImage, limusic treats it
as package-managed and offers a download link instead of self-updating.

Bumping the pin, hashes: put dummy `sha256-AAAA…=` values in `nix/hashes.json`, run
`nix build .#limusic-ttml`, and replace each hash with the one Nix reports (source,
then cargo vendor, then pnpm deps).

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
