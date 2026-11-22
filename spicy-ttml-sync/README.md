# TTML Sync — Spicy Lyrics auto-sync plugin

A Spicetify extension that upgrades **Spicy Lyrics** to word-level (karaoke)
sync when its lyrics providers come up empty, only unsynced text, or
line-level timings. It routes the current Spotify track through the
[TTML Fixer](../backend) Python backend and injects the generated TTML back
into Spicy Lyrics' local lyrics DB, where Spicy Lyrics picks it up on its
next lyrics load.

## What it does

On every song change, TTML Sync inspects what Spicy Lyrics currently has for
the track and chooses one of four modes:

| Spicy Lyrics state         | Default mode   | Backend path
|----------------------------|----------------|-----------------------------------------------
| No lyrics (`NO_LYRICS`)    | YouTube Music  | download audio → transcribe → align → TTML
| Static (unsynced text)     | YouTube Music  | download audio → align supplied lyrics → TTML
| Line-level synced          | Refine         | download audio → refine line timings → TTML
| Syllable (word-level)      | (untouched)    | nothing — Spicy Lyrics is already word-level

Three input modes are supported (any can be selected manually from the panel):

* **YouTube Music** (default): the backend uses `yt-dlp` to search and fetch the track's
  audio. It searches with the full Spotify title, all artists, album, and
  duration first across YouTube Music and regular YouTube, then uses narrower
  queries only as fallbacks. It verifies the downloaded duration matches the
  Spotify track's expected duration (within 5% / 8s, whichever is larger),
  and aligns it. No local audio file required.
* **Transcribe**: the backend transcribes a local audio file you pick.
* **Align lyrics**: you supply unsynced lyrics text and a local audio file; the
  backend aligns the words to the audio.
* **Refine line sync**: you supply a local audio file; the backend upgrades the
  line-level timings Spicy Lyrics already has to word-level.

## Why a local audio file sometimes is needed

Spotify's DRM prevents Spicetify extensions from reading the track's raw
audio bytes. The YouTube Music mode avoids this entirely by downloading a
matching copy on the backend. When the downloaded audio fails the duration
check (live version, remix, radio edit), the panel surfaces the error and you
can fall back to picking a local file you already have.

## Installing

### Prerequisites

* [Spicetify](https://spicetify.app) with the
  [Spicy Lyrics](https://github.com/Spikerko/spicy-lyrics) extension installed
* The TTML Fixer backend running (see `../backend/README.md`):
  ```bash
  cd ../backend && uv sync && uv run uvicorn ttml_fixer.main:app --port 8000
  ```
* `yt-dlp`, `ffmpeg`, and `ffprobe` on the backend's `PATH` for the YouTube Music mode:
  ```bash
  pipx install yt-dlp
  sudo apt install ffmpeg     # provides ffprobe
  ```

### Install the extension

```bash
cd spicy-ttml-sync
bun install
bun run build
cp ttml-sync.mjs "$(spicetify path userdata)/Extensions/"
spicetify config extensions ttml-sync.mjs
spicetify apply
```

Restart Spotify. You should see a "TTML Sync" item in the Spicetify menu
and an inline pill in the now-playing bar whenever Spicy Lyrics lacks
word-level sync for the current track.

## Configuration

Open the Spicetify menu → "TTML Sync: open panel" to open the sync panel, or
"TTML Sync: settings" to open the standalone settings page. The sync panel
also has a Settings button. The backend URL defaults to the local service,
`http://127.0.0.1:8000`; point it at a remote deployment deliberately.
Changes are applied immediately and persisted in `localStorage` under the
`TTMLSync.*` keys.

A backend running with `TTML_FIXER_PUBLIC_INSTANCE=true` requires a bearer
token: set it in the settings page's **API token** field. The token is stored
in `localStorage` (`TTMLSync.apiToken`) and only ever sent as
`Authorization: Bearer …` to the configured backend URL. Leave it empty for a
local backend — no header is sent at all.

Environment variables for the backend [`downloader.py`](../backend/src/ttml_fixer/services/downloader.py):

| Variable                          | Default | Purpose
|-----------------------------------|---------|---------------------------------------------------
| `TTML_FIXER_ENABLE_DOWNLOAD`      | `true`  | Gate yt-dlp usage entirely.
| `TTML_FIXER_DURATION_PCT`         | `5`     | Allowed % duration mismatch.
| `TTML_FIXER_DURATION_ABS_S`       | `8`     | Allowed absolute (s) duration mismatch.

## How it talks to Spicy Lyrics

Spicy Lyrics persists lyrics in an IndexedDB named `spicylyrics`, object
store `lyricsStore`, keyed by track URI. The store holds a raw TTML string.
On a track change Spicy Lyrics' `LocalLyricsManager.get(uri)` reads the
local DB *before* its remote provider API and parses any TTML it finds via
its `ParseTTML` helper, rendering it as word-level "Syllable" lyrics.

The modern provider cache is a separate Cache API store named
`SpicyLyrics_LyricsStore_g1`. The `g1` name does not change when the envelope
version changes: upstream 6.4.70 still writes `CacheVersion: 6`, and TTML Sync
keeps versions 1 through 6 readable. Compatibility was checked against
Spicy Lyrics 6.4.70; its database, raw-TTML format, parser, lookup order, and
song-change refresh contract remain unchanged from 6.4.10. The provider cache is
used for detection only;
generated TTML is written to the local IndexedDB store above.

TTML Sync writes the backend's TTML output to that same store (so the sync
survives restarts when "persistent" is selected) and re-emits Spicetify's
`songchange` event to request a Spicy Lyrics re-fetch. A separate
`ttml-sync-cache` IndexedDB manifest records the recording/version identity for
each generated entry. URI-only or other-version entries are ignored and
cleared before detection, so a live/remix/remaster cannot reuse the wrong
TTML. It never imports Spicy Lyrics' modules — it opens the DB directly via the
IndexedDB API.

The current upstream keeps the already-applied lyrics payload in a private
in-memory state atom and checks it before the local DB. If the same track is
already rendered, upstream can short-circuit a synthetic same-track refresh;
the saved TTML is still picked up on the next fresh lyrics load, such as after
switching away and back to the track.

While a job is running, the client checks its status at a randomized interval
between two and five minutes to avoid putting unnecessary load on the backend.
It waits up to 60 minutes for CPU-bound jobs to complete.

## Development

```bash
cd spicy-ttml-sync
bun install
bun run dev          # rebuild on save
bun run verify       # build, typecheck, bundle checks, runtime panel smoke test
bun run upstream:pull # update ../spicy-lyrics and review upstream releases
spicetify watch      # (in another terminal) live-reload the extension
```

## Upstream maintenance

`spicy-ttml-sync/scripts/pull-spicy-lyrics.mjs` is the required updater for the
[Spicy Lyrics](https://github.com/Spikerko/spicy-lyrics) integration. It keeps a
shallow checkout in the ignored repository-root directory `../spicy-lyrics`,
fetches the latest stable GitHub releases, prints release-note lines relevant to
TTML Sync, and verifies the database, raw-TTML, parser, and lookup-order
contract. It writes the detailed report to
`.spicy-lyrics-pull-report.json` in this directory.

Run `bun run upstream:pull` before changing the extension. Read the report and
inspect the pulled source whenever a release changes local lyrics storage,
TTML parsing, caching, providers, Spotify APIs, or playback events. Follow the
repository-root `AGENTS.md` instructions to implement compatibility changes,
run `bun run verify`, and commit the complete maintenance update.
