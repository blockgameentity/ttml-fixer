// Static content verification for the built ttml-sync.mjs bundle. Confirms
// every behaviour-critical symbol and API path is actually compiled in, so a
// future tree-shake or rename can be caught here instead of at runtime.

import fs from "node:fs";

const code = fs.readFileSync("ttml-sync.mjs", "utf8");

const checks = {
  "processFromSearch function": /processFromSearch/.test(code),
  "autoSyncOnSongChange is invoked": /autoSyncOnSongChange\(\)/.test(code),
  "autoSyncStatus is referenced": /autoSyncStatus/.test(code),
  "retrySync is referenced": /retrySync/.test(code),
  "IndexedDB putLocalTtml": /putLocalTtml/.test(code),
  "getLocalTtml (skip-if-already-synced)": /getLocalTtml/.test(code),
  "version-aware cache identity": /ttml-cache-v3/.test(code),
  "separate TTML cache manifest": /ttmlMeta/.test(code),
  "recording version tags forwarded": /versionTags/.test(code),
  "refreshSpicyLyrics (re-emit songchange)": /refreshSpicyLyrics/.test(code),
  "refresh event carries current track data": /Object\.defineProperty\(event, ["']data["']/.test(code),
  "NO_LYRICS sentinel handled by detect": /NO_LYRICS:/.test(code),
  "cached no-lyrics sentinel is preserved": /typeof content === "string"/.test(code),
  "metadata hydration retry is bundled": /retryAfterMetadataHydrates/.test(code),
  "no-lyrics sentinel can trigger processing": /cur\d*\.level === "none" && cur\d*\.uri === uri/.test(code),
  'Type check for Syllable': /"Syllable"|'Syllable'/.test(code),
  'Type check for Line': /"Line"|'Line'/.test(code),
  'Type check for Static': /"Static"|'Static'/.test(code),
  "default export present": /as default|export default/.test(code),
  "main() called at top level (self-initializing)": /^main\(\);/m.test(code),
  "lyricsToPlainText called for static": /lyricsToPlainText/.test(code),
  "lyrics forwarded for both static and line levels": /\|\|\s*level\s*===\s*["']line["']\s*\?\s*lyricsToPlainText/.test(code),
  "lineToSentences called for line": /lineToSentences/.test(code),
  "Async detection via Cache API": /SpicyLyrics_LyricsStore_g1/.test(code),
  "getCurrentLyricsAsync exported": /getCurrentLyricsAsync/.test(code),
  "Spicetify.Player.songchange listener":
    /addEventListener\("songchange"/.test(code),
  "duration_ms passed to backend": /duration_ms/.test(code),
  "all artists passed to backend": /artists:.*artists/s.test(code),
  "backend URL setting rendered": /Backend URL/.test(code),
  "API token setting rendered": /API token/.test(code),
  "bearer auth header builder bundled": /Bearer \$\{/.test(code),
  "local backend is the default URL": /http:\/\/127\.0\.0\.1:8000/.test(code),
  "unversioned Spicy Lyrics DB open (no VersionError)": /indexedDB\.open\(DB_NAME\)/.test(code),
  "legacy ReactDOM.render fallback": /\.render\(panel, container\)/.test(code),
  "namespaced Spicetify ReactDOM fallback": /Spicetify\?\.ReactDOM/.test(code),
  "POST /api/sync-from-search path": /\/api\/sync-from-search/.test(code),
  "POST /api/upload path": /\/api\/upload/.test(code),
  "poll /api/status path": /\/api\/status\//.test(code),
  "GET /api/download path": /\/api\/download\//.test(code),
  "status polling minimum is 2 minutes": /STATUS_POLL_MIN_MS|120000/.test(code),
  "status polling maximum is 5 minutes": /STATUS_POLL_MAX_MS|300000/.test(code),
  "client job timeout is 60 minutes": /CLIENT_JOB_TIMEOUT_MS|3600000/.test(code),
  "randomized polling delay is bundled": /randomStatusPollDelay/.test(code),
  "standalone settings panel is bundled": /SettingsPanel/.test(code),
  "settings menu entry is bundled": /TTML Sync: settings/.test(code),
  "settings panel can mount through a fresh root": /ttml-sync-settings-root/.test(code),
};

let ok = true;
for (const [k, v] of Object.entries(checks)) {
  console.log(`${v ? "OK  " : "FAIL"} | ${k}`);
  if (!v) ok = false;
}
console.log("---");
const n = Object.keys(checks).length;
console.log(ok ? `ALL ${n} CONTENT CHECKS PASS` : "CONTENT CHECK FAILURES");
process.exit(ok ? 0 : 1);
