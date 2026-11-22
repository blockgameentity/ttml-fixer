// Regression test: refreshSpicyLyrics must clear the legacy persisted lyrics
// value before dispatching songchange. Spicetify dispatches listeners
// synchronously, so clearing it afterwards lets the upstream fetch return the
// old same-track payload before it reaches the local TTML DB.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import esbuild from "esbuild";

const outfile = ".inject-refresh-test.mjs";
const TRACK_URI = "spotify:track:refresh-test";
let removedBeforeDispatch = false;
const values = new Map();

globalThis.localStorage = {
  getItem(key) {
    return values.has(key) ? values.get(key) : null;
  },
  setItem(key, value) {
    values.set(key, String(value));
  },
  removeItem(key) {
    values.delete(key);
  },
};

globalThis.Spicetify = {
  Player: {
    data: { item: { uri: TRACK_URI } },
    dispatchEvent(event) {
      assert.equal(event.type, "songchange");
      assert.deepEqual(event.data, { item: { uri: TRACK_URI } });
      removedBeforeDispatch = !values.has("SpicyLyrics_LyricsData");
    },
  },
};

try {
  await esbuild.build({
    entryPoints: ["src/inject.ts"],
    bundle: true,
    format: "esm",
    outfile,
    platform: "browser",
  });
  const inject = await import(`./${outfile}?refresh=${Date.now()}`);

  values.set("SpicyLyrics_LyricsData", JSON.stringify({ uri: TRACK_URI, Type: "Line" }));
  inject.refreshSpicyLyrics(TRACK_URI);

  assert.equal(removedBeforeDispatch, true, "legacy state must be cleared before refresh dispatch");
  assert.equal(values.has("SpicyLyrics_LyricsData"), false);
  console.log("INJECT REFRESH TEST PASS");
} finally {
  await fs.rm(outfile, { force: true });
}
