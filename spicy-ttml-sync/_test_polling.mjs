import assert from "node:assert/strict";
import fs from "node:fs/promises";
import esbuild from "esbuild";

const outfile = "polling-test-bundle.mjs";
const backendOutfile = "backend-polling-test-bundle.mjs";
try {
  await esbuild.build({
    entryPoints: ["src/polling.ts", "src/backend.ts"],
    bundle: true,
    format: "esm",
    platform: "browser",
    outdir: ".polling-test-build",
  });
  const polling = await import(`./.polling-test-build/polling.js?test=${Date.now()}`);

  assert.equal(polling.STATUS_POLL_MIN_MS, 2 * 60_000);
  assert.equal(polling.STATUS_POLL_MAX_MS, 5 * 60_000);
  assert.equal(polling.CLIENT_JOB_TIMEOUT_MS, 60 * 60_000);
  assert.equal(polling.randomStatusPollDelay(0), polling.STATUS_POLL_MIN_MS);
  assert.equal(
    polling.randomStatusPollDelay(0.999999999),
    polling.STATUS_POLL_MAX_MS,
  );

  for (const sample of [0, 0.1, 0.5, 0.9, 0.999999999, -1, 2]) {
    const delay = polling.randomStatusPollDelay(sample);
    assert.ok(
      delay >= polling.STATUS_POLL_MIN_MS &&
        delay <= polling.STATUS_POLL_MAX_MS,
      `delay ${delay} was outside the configured range`,
    );
  }

  const abortController = new AbortController();
  let abortedSleepResolved = false;
  const pendingSleep = polling.sleep(60_000, abortController.signal).then(() => {
    abortedSleepResolved = true;
  });
  abortController.abort();
  await pendingSleep;
  assert.equal(abortedSleepResolved, true, "aborting a polling delay should resolve promptly");

  const backend = await import(`./.polling-test-build/backend.js?test=${Date.now()}`);
  const originalFetch = globalThis.fetch;
  const originalSetTimeout = globalThis.setTimeout;
  const requests = [];
  globalThis.setTimeout = (callback) => {
    callback();
    return 0;
  };
  globalThis.fetch = async (url, options = {}) => {
    requests.push({ url: String(url), method: options.method ?? "GET" });
    if (String(url).endsWith("/api/sync-from-search")) {
      return { ok: true, async json() { return { id: "job-1" }; } };
    }
    if (String(url).endsWith("/api/status/job-1")) {
      return { ok: true, async json() { return { id: "job-1", status: "completed" }; } };
    }
    if (String(url).endsWith("/api/download/job-1")) {
      return { ok: true, async text() { return "<ttml />"; } };
    }
    throw new Error(`Unexpected request: ${url}`);
  };
  try {
    const result = await backend.processFromSearch(
      { backendUrl: "https://backend.test", persistence: "persistent", autoSync: true,
        autoPrompt: true, hideInlinePrompt: false, clientPlaybackOffsetMs: 0,
        captureCorrections: false },
      null,
      null,
      null,
      null,
    );
    assert.equal(result.status, "completed");
    assert.equal(result.ttml, "<ttml />");
    assert.deepEqual(requests.map((request) => request.url), [
      "https://backend.test/api/sync-from-search",
      "https://backend.test/api/status/job-1",
      "https://backend.test/api/download/job-1",
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalSetTimeout;
  }

  console.log("POLLING TEST PASS");
} finally {
  await fs.rm(outfile, { force: true });
  await fs.rm(backendOutfile, { force: true });
  await fs.rm(".polling-test-build", { recursive: true, force: true });
}
