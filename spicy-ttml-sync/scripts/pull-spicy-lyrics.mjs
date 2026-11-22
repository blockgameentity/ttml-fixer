#!/usr/bin/env node

import { execFileSync } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  writeFileSync,
} from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const REPOSITORY_URL = "https://github.com/Spikerko/spicy-lyrics.git";
export const DEFAULT_BRANCH = "main";
export const DEFAULT_RELEASE_LIMIT = 10;

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const TTML_SYNC_DIR = resolve(SCRIPT_DIR, "..");
const REPOSITORY_ROOT = resolve(TTML_SYNC_DIR, "..");
const DEFAULT_CHECKOUT_DIR = join(REPOSITORY_ROOT, "spicy-lyrics");
const DEFAULT_REPORT_PATH = join(TTML_SYNC_DIR, ".spicy-lyrics-pull-report.json");

/** Release-note terms that can affect ttml-sync's direct integration boundary. */
export const RELEVANT_RELEASE_PATTERNS = Object.freeze([
  /ttml/i,
  /lyric/i,
  /local/i,
  /indexeddb/i,
  /cache/i,
  /parser/i,
  /spotify/i,
  /token/i,
  /provider/i,
  /store/i,
  /songchange/i,
  /upload/i,
  /api/i,
  /schema/i,
]);

/**
 * The intentionally small upstream contract used by ttml-sync. If one of
 * these checks fails, the puller exits non-zero so the integration must be
 * reviewed instead of silently drifting with Spicy Lyrics.
 */
export const UPSTREAM_CONTRACT_CHECKS = Object.freeze([
  {
    // Upstream opens this database at whatever version already exists and may
    // raise it (forks do too), so the version argument is deliberately not
    // part of the contract: only the database name is.  ttml-sync must never
    // request a fixed version either, or ``VersionError`` breaks injection as
    // soon as the stored version is higher.
    name: "IndexedDB database remains spicylyrics",
    file: "src/utils/db.ts",
    pattern: /openDB\s*\(\s*["']spicylyrics["']/,
  },
  {
    name: "lyrics object store remains lyricsStore",
    file: "src/utils/db.ts",
    pattern: /LyricsStore\s*:\s*["']lyricsStore["']/,
  },
  {
    name: "local manager writes raw TTML keyed by URI",
    file: "src/utils/Lyrics/manager/index.ts",
    pattern: /db\.put\s*\(\s*objStore\s*,\s*ttml\s*,\s*uri\s*\)/,
  },
  {
    name: "local manager parses TTML in the client",
    file: "src/utils/Lyrics/manager/index.ts",
    pattern: /ParseTTML\s*\(\s*data\s*\)/,
  },
  {
    name: "fetch path checks local lyrics before remote cache",
    file: "src/utils/Lyrics/fetchLyrics.ts",
    pattern: /LocalLyricsManager\.get\s*\(\s*uri\s*\)[\s\S]*?LyricsStore/,
  },
  {
    name: "lyrics Cache API remains g1 with envelope version 6",
    file: "src/utils/Lyrics/fetchLyrics.ts",
    pattern: /GetExpireStore(?:<[^>]+>)?\s*\(\s*["']SpicyLyrics_LyricsStore_g1["']\s*,\s*6\s*,/,
  },
  {
    name: "songchange handler reads the event track URI",
    file: "src/app.tsx",
    pattern: /event\?\.data\?\.item\?\.uri/,
  },
]);

function usage() {
  console.log(`Usage: node scripts/pull-spicy-lyrics.mjs [--json] [--help]

Fetches the ${REPOSITORY_URL} ${DEFAULT_BRANCH} branch into ../spicy-lyrics,
fetches the latest public GitHub releases, and checks the integration contract.

Environment overrides:
  TTML_SYNC_SPICY_LYRICS_REPO    Repository URL
  TTML_SYNC_SPICY_LYRICS_BRANCH  Branch or ref to pull (default: main)
  TTML_SYNC_SPICY_LYRICS_DIR     Checkout directory
  TTML_SYNC_RELEASE_LIMIT        Number of releases to inspect (default: 10)`);
}

function runGit(args, cwd) {
  try {
    return execFileSync("git", args, {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    }).trim();
  } catch (error) {
    const detail = String(error?.stderr ?? "").trim();
    const suffix = detail ? `: ${detail}` : "";
    throw new Error(`git ${args.join(" ")} failed${suffix}`);
  }
}

export function normalizeRemote(value) {
  return String(value ?? "")
    .trim()
    .replace(/\/+$/, "")
    .replace(/\.git$/i, "")
    .toLowerCase();
}

export function githubRepositorySlug(repositoryUrl) {
  const match = String(repositoryUrl ?? "").match(
    /github\.com[/:]([^/]+)\/([^/]+?)(?:\.git)?\/?$/i,
  );
  if (!match) {
    throw new Error(`Cannot derive a GitHub repository name from ${repositoryUrl}`);
  }
  return `${match[1]}/${match[2]}`;
}

export function relevantReleaseLines(body, limit = 12) {
  return String(body ?? "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .filter((line) => !/full changelog/i.test(line))
    .filter((line) => RELEVANT_RELEASE_PATTERNS.some((pattern) => pattern.test(line)))
    .slice(0, limit);
}

export function evaluateContract(files) {
  return UPSTREAM_CONTRACT_CHECKS.map((check) => ({
    name: check.name,
    file: check.file,
    ok: check.pattern.test(String(files?.[check.file] ?? "")),
  }));
}

function readContractFiles(checkoutDir) {
  const files = {};
  for (const check of UPSTREAM_CONTRACT_CHECKS) {
    if (check.file in files) continue;
    const path = join(checkoutDir, check.file);
    files[check.file] = existsSync(path) ? readFileSync(path, "utf8") : "";
  }
  return files;
}

function releaseDate(release) {
  return release?.published_at ?? release?.created_at ?? null;
}

function releaseRecord(release) {
  return {
    tag: release.tag_name ?? null,
    name: release.name ?? release.tag_name ?? null,
    publishedAt: releaseDate(release),
    url: release.html_url ?? null,
    relevantNotes: relevantReleaseLines(release.body),
  };
}

export async function fetchReleases(repositorySlug, limit = DEFAULT_RELEASE_LIMIT, fetchImpl = globalThis.fetch) {
  if (typeof fetchImpl !== "function") {
    throw new Error("Node 18 or newer is required because the puller uses the built-in fetch API");
  }
  const response = await fetchImpl(
    `https://api.github.com/repos/${repositorySlug}/releases?per_page=${encodeURIComponent(limit)}`,
    {
      headers: {
        Accept: "application/vnd.github+json",
        "User-Agent": "ttml-sync-upstream-puller",
      },
    },
  );
  if (!response.ok) {
    throw new Error(`GitHub releases API returned HTTP ${response.status}`);
  }
  const payload = await response.json();
  if (!Array.isArray(payload)) {
    throw new Error("GitHub releases API returned an unexpected response");
  }
  return payload
    .filter((release) => !release?.draft && !release?.prerelease && release?.tag_name)
    .sort((a, b) => Date.parse(releaseDate(b) ?? "") - Date.parse(releaseDate(a) ?? ""))
    .slice(0, limit)
    .map(releaseRecord);
}

function ensureCheckout({ repositoryUrl, branch, checkoutDir }) {
  mkdirSync(dirname(checkoutDir), { recursive: true });

  let beforeCommit = null;
  let cloned = false;
  if (!existsSync(join(checkoutDir, ".git"))) {
    if (existsSync(checkoutDir) && readdirSync(checkoutDir).length > 0) {
      throw new Error(
        `Refusing to replace non-empty directory without a git checkout: ${checkoutDir}`,
      );
    }
    runGit(
      [
        "clone",
        "--depth=1",
        "--branch",
        branch,
        "--single-branch",
        "--origin",
        "upstream",
        repositoryUrl,
        checkoutDir,
      ],
      REPOSITORY_ROOT,
    );
    cloned = true;
  } else {
    const remotes = runGit(["remote"], checkoutDir)
      .split(/\r?\n/)
      .map((remote) => remote.trim())
      .filter(Boolean);
    if (!remotes.includes("upstream")) {
      runGit(["remote", "add", "upstream", repositoryUrl], checkoutDir);
    }
    const actualRemote = runGit(["remote", "get-url", "upstream"], checkoutDir);
    if (normalizeRemote(actualRemote) !== normalizeRemote(repositoryUrl)) {
      throw new Error(
        `Checkout remote mismatch. Expected ${repositoryUrl}, found ${actualRemote}`,
      );
    }
    const dirty = runGit(["status", "--porcelain"], checkoutDir);
    if (dirty) {
      throw new Error(
        `Refusing to update a dirty upstream checkout at ${checkoutDir}. Review or discard its local changes first.`,
      );
    }
    beforeCommit = runGit(["rev-parse", "HEAD"], checkoutDir);
    runGit(["fetch", "--tags", "--prune", "upstream", branch], checkoutDir);
    runGit(["checkout", "--detach", "--force", "FETCH_HEAD"], checkoutDir);
  }

  const currentCommit = runGit(["rev-parse", "HEAD"], checkoutDir);
  let currentTag = null;
  try {
    currentTag = runGit(["describe", "--tags", "--exact-match", "HEAD"], checkoutDir);
  } catch {
    currentTag = null;
  }
  const subject = runGit(["show", "-s", "--format=%s", "HEAD"], checkoutDir);
  const committedAt = runGit(["show", "-s", "--format=%cI", "HEAD"], checkoutDir);

  return {
    checkoutDir,
    beforeCommit,
    currentCommit,
    currentTag,
    subject,
    committedAt,
    cloned,
    changed: cloned || beforeCommit !== currentCommit,
  };
}

function writeReport(report, reportPath) {
  mkdirSync(dirname(reportPath), { recursive: true });
  writeFileSync(reportPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");
}

function printHumanReport(report) {
  const checkout = relative(REPOSITORY_ROOT, report.checkout.checkoutDir) || ".";
  console.log(`spicy-lyrics puller`);
  console.log(`  checkout: ${checkout}`);
  console.log(`  commit:   ${report.checkout.currentCommit}${report.checkout.currentTag ? ` (${report.checkout.currentTag})` : ""}`);
  console.log(`  update:   ${report.checkout.cloned ? "cloned" : report.checkout.changed ? "updated" : "already current"}`);

  if (report.releaseError) {
    console.log(`  releases: ERROR: ${report.releaseError}`);
  } else if (report.latestRelease) {
    console.log(
      `  latest:   ${report.latestRelease.tag} (${report.latestRelease.publishedAt ?? "unknown date"})`,
    );
    const relevant = report.releases.filter((release) => release.relevantNotes.length > 0);
    if (relevant.length === 0) {
      console.log("  notes:    no relevant release-note lines matched");
    } else {
      console.log("  relevant release notes:");
      for (const release of relevant) {
        console.log(`    ${release.tag}:`);
        for (const line of release.relevantNotes) console.log(`      ${line}`);
      }
    }
  } else {
    console.log("  releases: no stable releases returned");
  }

  const passed = report.contractChecks.filter((check) => check.ok).length;
  console.log(`  contract: ${passed}/${report.contractChecks.length} checks passed`);
  for (const check of report.contractChecks) {
    console.log(`    ${check.ok ? "PASS" : "FAIL"}: ${check.name} (${check.file})`);
  }
  console.log(`  report:   ${relative(REPOSITORY_ROOT, report.reportPath)}`);
  if (report.releaseError || report.contractChecks.some((check) => !check.ok)) {
    console.log("  action:   review the upstream changes before continuing");
  }
}

export async function main(argv = process.argv.slice(2)) {
  if (argv.includes("--help") || argv.includes("-h")) {
    usage();
    return 0;
  }

  const repositoryUrl = process.env.TTML_SYNC_SPICY_LYRICS_REPO || REPOSITORY_URL;
  const branch = process.env.TTML_SYNC_SPICY_LYRICS_BRANCH || DEFAULT_BRANCH;
  const checkoutDir = resolve(
    process.env.TTML_SYNC_SPICY_LYRICS_DIR || DEFAULT_CHECKOUT_DIR,
  );
  const reportPath = resolve(
    process.env.TTML_SYNC_SPICY_LYRICS_REPORT || DEFAULT_REPORT_PATH,
  );
  const releaseLimit = Math.max(
    1,
    Number.parseInt(
      process.env.TTML_SYNC_RELEASE_LIMIT || String(DEFAULT_RELEASE_LIMIT),
      10,
    ) || DEFAULT_RELEASE_LIMIT,
  );

  const checkout = ensureCheckout({ repositoryUrl, branch, checkoutDir });
  let releases = [];
  let releaseError = null;
  try {
    releases = await fetchReleases(githubRepositorySlug(repositoryUrl), releaseLimit);
  } catch (error) {
    releaseError = error instanceof Error ? error.message : String(error);
  }

  const report = {
    generatedAt: new Date().toISOString(),
    repository: repositoryUrl,
    branch,
    checkout,
    latestRelease: releases[0] ?? null,
    releases,
    releaseError,
    contractChecks: evaluateContract(readContractFiles(checkoutDir)),
    reportPath,
  };
  writeReport(report, reportPath);

  if (argv.includes("--json")) console.log(JSON.stringify(report, null, 2));
  else printHumanReport(report);

  return releaseError || report.contractChecks.some((check) => !check.ok) ? 2 : 0;
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))) {
  main().then(
    (code) => {
      if (code) process.exitCode = code;
    },
    (error) => {
      console.error(`spicy-lyrics puller failed: ${error instanceof Error ? error.message : String(error)}`);
      process.exitCode = 1;
    },
  );
}
