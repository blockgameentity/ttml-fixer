import assert from "node:assert/strict";
import fs from "node:fs/promises";
import esbuild from "esbuild";

const outfile = ".cache-identity-test.mjs";
try {
  await esbuild.build({
    entryPoints: ["src/cache-identity.ts"],
    bundle: true,
    format: "esm",
    outfile,
    platform: "browser",
  });
  const cache = await import(`./${outfile}?test=${Date.now()}`);
  const common = {
    spotifyUri: "spotify:track:versioned",
    spotifyId: "versioned",
    title: "Example Song",
    artists: ["Example Artist"],
    album: "Example Album",
    durationMs: 180000,
  };

  const base = cache.trackCacheKey({ ...common, versionTags: [] });
  const live = cache.trackCacheKey({ ...common, versionTags: ["live"] });
  const remix = cache.trackCacheKey({ ...common, versionTags: ["remix"] });
  const explicit = cache.trackCacheKey({ ...common, title: "Example Song (Explicit)", versionTags: [] });
  const clean = cache.trackCacheKey({ ...common, title: "Example Song (Clean)", versionTags: [] });
  assert.notEqual(base, live, "live recordings must not reuse the base cache entry");
  assert.notEqual(base, remix, "remixes must not reuse the base cache entry");
  assert.notEqual(live, remix, "different recording versions must remain isolated");
  assert.deepEqual(cache.versionTagsForTrack("Example Song (Live Remix)"), ["live", "remix"]);
  assert.notEqual(explicit, clean, "explicit and clean recordings must remain isolated");
  assert.deepEqual(cache.versionTagsForTrack("Example Song (Explicit)"), ["explicit"]);
  assert.deepEqual(cache.versionTagsForTrack("Example Song (Clean)"), ["clean"]);

  console.log("CACHE IDENTITY TEST PASS");
} finally {
  await fs.rm(outfile, { force: true });
}
