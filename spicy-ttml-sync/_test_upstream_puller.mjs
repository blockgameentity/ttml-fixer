import assert from "node:assert/strict";
import {
  evaluateContract,
  fetchReleases,
  githubRepositorySlug,
  normalizeRemote,
  relevantReleaseLines,
} from "./scripts/pull-spicy-lyrics.mjs";

assert.equal(
  normalizeRemote("https://github.com/Spikerko/spicy-lyrics.git/"),
  "https://github.com/spikerko/spicy-lyrics",
);
assert.equal(
  githubRepositorySlug("https://github.com/Spikerko/spicy-lyrics.git"),
  "Spikerko/spicy-lyrics",
);

assert.deepEqual(
  relevantReleaseLines(
    "# Update\n- Better animations\n- Moved the TTML parser to the client\n- Fixed the local lyrics DB",
  ),
  ["- Moved the TTML parser to the client", "- Fixed the local lyrics DB"],
);

const contractFiles = {
  "src/utils/db.ts": `openDB("spicylyrics", 1); LyricsStore: "lyricsStore";`,
  "src/utils/Lyrics/manager/index.ts":
    "db.put(objStore, ttml, uri); const parsed = ParseTTML(data);",
  "src/utils/Lyrics/fetchLyrics.ts":
    "const localLyric = await LocalLyricsManager.get(uri); if (LyricsStore) {} GetExpireStore(\"SpicyLyrics_LyricsStore_g1\", 6, {});",
  "src/app.tsx": "const songUri = event?.data?.item?.uri;",
};
assert.ok(evaluateContract(contractFiles).every((check) => check.ok));

// The Cache API envelope version is the part of the contract that moves most
// often. A stale version in this file must fail loudly instead of passing, or
// the puller would keep saying "all good" while detection reads nothing.
const staleCacheVersion = evaluateContract({
  ...contractFiles,
  "src/utils/Lyrics/fetchLyrics.ts":
    "const localLyric = await LocalLyricsManager.get(uri); if (LyricsStore) {} GetExpireStore(\"SpicyLyrics_LyricsStore_g1\", 4, {});",
});
const staleCheck = staleCacheVersion.find((check) => check.name.includes("Cache API"));
assert.equal(staleCheck?.ok, false, "a stale Cache API envelope version must fail the contract");

const releases = await fetchReleases(
  "Spikerko/spicy-lyrics",
  2,
  async () => ({
    ok: true,
    async json() {
      return [
        {
          tag_name: "6.3.10",
          name: "6.3.10",
          published_at: "2026-08-26T13:41:32Z",
          html_url: "https://github.com/Spikerko/spicy-lyrics/releases/tag/6.3.10",
          body: "- Moved TTML parser to the client",
          draft: false,
          prerelease: false,
        },
        {
          tag_name: "6.3.9-rc",
          name: "6.3.9-rc",
          published_at: "2026-08-25T13:41:32Z",
          body: "- parser preview",
          draft: false,
          prerelease: true,
        },
      ];
    },
  }),
);
assert.equal(releases.length, 1);
assert.equal(releases[0].tag, "6.3.10");
assert.deepEqual(releases[0].relevantNotes, ["- Moved TTML parser to the client"]);

console.log("upstream puller tests passed");
