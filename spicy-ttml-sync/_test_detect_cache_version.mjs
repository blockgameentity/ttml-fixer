// Regression test: Spicy Lyrics keeps the Cache API store name
// "SpicyLyrics_LyricsStore_g1" but has shipped envelope versions 1 through 6
// (6.4.70 still writes CacheVersion 6). Detection must accept every known version,
// including the current v6 entry, instead of reporting "no lyrics found" for
// lyrics Spicy Lyrics already fetched (e.g. line-level lyrics "Provided by:
// Apple Music").
//
// This test stubs the Cache API and the legacy localStorage sources and drives
// the bundled detection through getCurrentLyricsAsync: every known version must
// be detected as line-level, an unknown version must still fall through, and
// expired or missing entries must keep reporting "none".
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import esbuild from "esbuild";

const outfile = "detect-cache-version-test.mjs";

globalThis.localStorage = {
  length: 0,
  getItem() { return null; },
  setItem() {},
};

const TRACK_URI = "spotify:track:6RpZD9LVtYDaLfdqzxTmSs";
const TRACK_ID = "6RpZD9LVtYDaLfdqzxTmSs";

function makeLineLyricsData() {
  return {
    Type: "Line",
    uri: TRACK_URI,
    Content: [
      { Text: "First line", StartTime: 12.5, EndTime: 18.2 },
      { Text: "Second line", StartTime: 18.4, EndTime: 24.9 },
    ],
  };
}

function makeSyllableLyricsData({ fallback = false } = {}) {
  return {
    Type: "Syllable",
    uri: TRACK_URI,
    Content: [
      {
        Type: "Vocal",
        Lead: {
          StartTime: 12.5,
          EndTime: 18.2,
          Syllables: fallback
            ? [{ Text: "Fallback line", IsPartOfWord: false, StartTime: 12.5, EndTime: 18.2 }]
            : [
                { Text: "Word", IsPartOfWord: false, StartTime: 12.5, EndTime: 14.2 },
                { Text: "level", IsPartOfWord: false, StartTime: 14.3, EndTime: 18.2 },
              ],
        },
      },
    ],
  };
}

globalThis.caches = {
  async open(storeName) {
    assert.equal(storeName, "SpicyLyrics_LyricsStore_g1");
    return {
      async match(requestUrl) {
        assert.equal(requestUrl, `/${TRACK_ID}`);
        const entry = globalThis.__testCacheEntry;
        if (!entry) return undefined;
        return new Response(JSON.stringify(entry), {
          headers: { "Content-Type": "application/json" },
        });
      },
    };
  },
};

try {
  await esbuild.build({
    entryPoints: ["src/detect.ts"],
    bundle: true,
    format: "esm",
    outfile,
    platform: "browser",
  });
  const detect = await import(`./${outfile}?detect-cache=${Date.now()}`);

  let cur;
  const knownVersions = [1, 2, 3, 4, 5, 6];
  for (const version of knownVersions) {
    globalThis.__testCacheEntry = {
      CacheVersion: version,
      ExpiresAt: Date.now() + 60_000,
      Content: makeLineLyricsData(),
    };
    cur = await detect.getCurrentLyricsAsync(TRACK_URI);
    assert.equal(cur.level, "line", `v${version} cache entry must be detected`);
    assert.equal(cur.uri, TRACK_URI);
    assert.ok(Array.isArray(cur.data?.Content));
  }

  // The current upstream envelope. Asserted explicitly so a future bump shows
  // up here as the one version that must be re-checked against the store.
  globalThis.__testCacheEntry = {
    CacheVersion: 6,
    ExpiresAt: Date.now() + 60_000,
    Content: makeLineLyricsData(),
  };
  cur = await detect.getCurrentLyricsAsync(TRACK_URI);
  assert.equal(cur.level, "line", "current v6 cache entry must be detected");

  // An unrecognised envelope version is not treated as lyrics.
  globalThis.__testCacheEntry = {
    CacheVersion: 99,
    ExpiresAt: Date.now() + 60_000,
    Content: makeLineLyricsData(),
  };
  cur = await detect.getCurrentLyricsAsync(TRACK_URI);
  assert.equal(cur.level, "none", "unknown cache versions must be ignored");

  // A Word document with one parser fallback syllable per line is only
  // line-level timing. Do not let accepting v6 make auto-sync skip it.
  globalThis.__testCacheEntry = {
    CacheVersion: 6,
    ExpiresAt: Date.now() + 60_000,
    Content: makeSyllableLyricsData({ fallback: true }),
  };
  cur = await detect.getCurrentLyricsAsync(TRACK_URI);
  assert.equal(cur.level, "line", "line-level Syllable fallback must be refinable");

  // Independent syllable spans are genuine word-level timing.
  globalThis.__testCacheEntry = {
    CacheVersion: 6,
    ExpiresAt: Date.now() + 60_000,
    Content: makeSyllableLyricsData(),
  };
  cur = await detect.getCurrentLyricsAsync(TRACK_URI);
  assert.equal(cur.level, "syllable", "independent syllable timings must remain word-level");

  // No_LYRICS sentinel string inside a v6 entry: authoritative "none".
  globalThis.__testCacheEntry = {
    CacheVersion: 6,
    ExpiresAt: Date.now() + 60_000,
    Content: `NO_LYRICS:${TRACK_URI}`,
  };
  cur = await detect.getCurrentLyricsAsync(TRACK_URI);
  assert.equal(cur.level, "none");
  assert.equal(cur.uri, TRACK_URI);

  // Expired entry: treated as not cached, falls through to "none".
  globalThis.__testCacheEntry = {
    CacheVersion: 6,
    ExpiresAt: Date.now() - 60_000,
    Content: makeLineLyricsData(),
  };
  cur = await detect.getCurrentLyricsAsync(TRACK_URI);
  assert.equal(cur.level, "none");

  // No cache entry at all: "none".
  globalThis.__testCacheEntry = null;
  cur = await detect.getCurrentLyricsAsync(TRACK_URI);
  assert.equal(cur.level, "none");

  console.log("DETECT CACHE VERSION TEST PASS");
} finally {
  await fs.rm(outfile, { force: true });
}
