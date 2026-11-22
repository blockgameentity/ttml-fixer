import assert from "node:assert/strict";
import fs from "node:fs/promises";
import esbuild from "esbuild";

const outfile = "settings-test-bundle.mjs";
const stored = new Map();
globalThis.localStorage = {
  getItem(key) { return stored.has(key) ? stored.get(key) : null; },
  setItem(key, value) { stored.set(key, String(value)); },
};

try {
  await esbuild.build({
    entryPoints: ["src/settings.ts"],
    bundle: true,
    format: "esm",
    outfile,
    platform: "browser",
  });
  const settings = await import(`./${outfile}?test=${Date.now()}`);

  assert.equal(settings.getSettings().backendUrl, "http://127.0.0.1:8000");
  assert.equal(settings.getSettings().apiToken, "");
  assert.deepEqual(settings.authHeaders(settings.getSettings()), {});

  settings.setSetting("backendUrl", "https://cpu.example.test");
  settings.setSetting("apiToken", "  secret-token  ");
  settings.setSetting("autoSync", false);
  settings.setSetting("clientPlaybackOffsetMs", 125);
  const saved = settings.getSettings();
  assert.equal(saved.backendUrl, "https://cpu.example.test");
  // A bearer token is trimmed and only ever sent as an Authorization header.
  assert.equal(saved.apiToken, "secret-token");
  assert.deepEqual(settings.authHeaders(saved), { Authorization: "Bearer secret-token" });
  assert.equal(saved.autoSync, false);
  assert.equal(saved.clientPlaybackOffsetMs, 125);

  // Malformed values never reach a request.
  settings.setSetting("backendUrl", "not a url");
  settings.setSetting("apiToken", "   ");
  assert.equal(settings.getSettings().backendUrl, "http://127.0.0.1:8000");
  assert.deepEqual(settings.authHeaders(settings.getSettings()), {});

  settings.setSetting("clientPlaybackOffsetMs", "not-a-number");
  assert.equal(settings.getSettings().clientPlaybackOffsetMs, 0);

  console.log("SETTINGS TEST PASS");
} finally {
  await fs.rm(outfile, { force: true });
}
