# Agent instructions

## `spicy-ttml-sync` maintenance

These instructions are mandatory for every task that touches anything under
`spicy-ttml-sync/`, including a seemingly small build, API, UI, or dependency
change. Do not skip the upstream review because a change appears unrelated.

### Required upstream review

1. From the repository root, run:

   ```bash
   cd spicy-ttml-sync
   bun run upstream:pull
   cd ..
   ```

   The puller clones or updates `https://github.com/Spikerko/spicy-lyrics.git`
   in the ignored `spicy-lyrics/` checkout, fetches the latest stable GitHub
   releases, writes a machine-readable report to
   `spicy-ttml-sync/.spicy-lyrics-pull-report.json`, and checks the integration
   contract. A non-zero result is a review blocker, not permission to continue
   without reading the report.

2. Read the puller output and report. Review every relevant release-note line,
   not just the newest version number. Inspect the pulled upstream sources when
   a release mentions lyrics, TTML, the local database, IndexedDB, caching,
   parsing, providers, uploads, Spotify APIs, or playback events.

3. Compare these boundaries with the local implementation:

   - Spicy Lyrics' local database name and object-store name.
   - The URI-keyed raw TTML value written by `src/inject.ts`.
   - The upstream client-side TTML parser and the shape consumed by detection.
   - Spicy Lyrics' current in-memory, Cache API, and local-lyrics lookup order.
   - The song-change or refresh mechanism used after an injection.
   - Track/version identity and cache invalidation behavior.

   Never import Spicy Lyrics' private modules into ttml-sync. Direct IndexedDB
   access is intentional, but it must be re-verified against the pulled source
   after upstream changes.

### Required implementation and validation

4. If the upstream review exposes a relevant change, implement the required
   compatibility update in ttml-sync in the same task. Add or update a focused
   regression test and update the ttml-sync README when the integration or
   operational workflow changes. Do not merely document a known incompatibility
   and leave it unresolved.

5. Run the complete extension verification workflow after all changes:

   ```bash
   cd spicy-ttml-sync
   bun run verify
   cd ..
   git diff --check
   git status --short
   ```

   Fix failures and rerun the workflow. The ignored `spicy-lyrics/` checkout,
   release report, and any credentials must never be committed or bundled.

6. Review the final diff, then create a git commit for the complete change.
   The task is not complete until the upstream pull, release review, required
   compatibility work, verification workflow, and commit have all been done.

### Current baseline observed during setup

At the time these instructions were added, the latest stable upstream release
was `6.3.10` (2026-08-26). Its relevant notes mention simplifying the Local
TTML DB upload flow and moving the TTML parser to the client. The release still
uses the `spicylyrics` IndexedDB database, `lyricsStore` object store, URI-keyed
raw TTML entries, and a client-side `LocalLyricsManager` parser. Its
`songchange` listener also expects `event.data.item.uri` before it fetches
lyrics, so ttml-sync's refresh event includes that payload. Future puller runs
must re-check all of these conclusions rather than assuming the baseline
remains valid.
