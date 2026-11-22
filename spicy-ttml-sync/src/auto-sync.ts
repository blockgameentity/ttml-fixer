// Fully automatic sync runner. On every song change (and when Spicy Lyrics
// first reports its lyrics state), this decides whether the backend needs to
// run and, if so, drives the download → process → inject flow with no user
// interaction. A toast surfaces what happened (or why it skipped), and the
// inline pill only appears when auto-sync is disabled in settings or has
// already tried and failed for the current track.

import { getSettings, Settings } from "./settings";
import {
  getCurrentLyrics,
  getCurrentLyricsAsync,
  lyricSourceLines,
  lyricsToPlainText,
  lineToSentences,
  SyncLevel,
} from "./detect";
import { processFromSearch, ProcessResult, TrackContext } from "./backend";
import { putLocalTtml, refreshSpicyLyrics, getLocalTtml } from "./inject";
import { trackCacheKey, versionTagsForTrack } from "./cache-identity";

/** Avoid double-running for the same recording/version, not just its URI. */
const syncedKeys = new Set<string>();
const failedKeys = new Set<string>();
const metadataRetryTimers = new Map<string, ReturnType<typeof setTimeout>>();
let activeCacheKey: string | null = null;

function currentTrackUri(): string | undefined {
  return Spicetify?.Player?.data?.item?.uri;
}

function currentTrackDurationMs(): number | null {
  const d = Spicetify?.Player?.data?.item?.duration;
  if (typeof d === "object" && d && typeof d.milliseconds === "number") {
    return d.milliseconds;
  }
  if (typeof d === "number") return d;
  return null;
}

function currentTrackCacheKey(): string | null {
  const item: any = Spicetify?.Player?.data?.item ?? {};
  const uri = currentTrackUri();
  if (!uri) return null;
  return trackCacheKey({
    spotifyUri: uri,
    spotifyId: uri.startsWith("spotify:track:") ? uri.split(":")[2] : undefined,
    title: item.name,
    artists: Array.isArray(item.artists) ? item.artists.map((a: any) => a?.name).filter(Boolean) : [],
    album: item.album?.name,
    durationMs: currentTrackDurationMs() ?? undefined,
    versionTags: versionTagsForTrack(item.name, item.album?.name),
  });
}

function currentTrackContext(level: SyncLevel, lyricData?: any): TrackContext {
  const item: any = Spicetify?.Player?.data?.item ?? {};
  const uri = currentTrackUri();
  const settings = getSettings();
  const sourceLines = lyricSourceLines(lyricData);
  return {
    spotifyUri: uri,
    spotifyId: uri?.startsWith("spotify:track:") ? uri.split(":")[2] : undefined,
    title: item.name,
    artists: Array.isArray(item.artists) ? item.artists.map((a: any) => a?.name).filter(Boolean) : undefined,
    album: item.album?.name,
    albumArtist: item.album?.artists?.[0]?.name,
    durationMs: currentTrackDurationMs() ?? undefined,
    versionTags: versionTagsForTrack(item.name, item.album?.name),
    lyricsLevel: level,
    sourceLines: sourceLines.length ? sourceLines : undefined,
    clientPlaybackOffsetMs: settings.clientPlaybackOffsetMs,
    provenance: {
      lyricsLevel: level,
      sourceLineCount: sourceLines.length,
      sourceLinesPreserved: sourceLines.length > 0,
    },
  };
}

function toast(kind: "info" | "error" | "success", msg: string) {
  try {
    if (kind === "error") Spicetify?.showNotification?.(msg, true);
    else Spicetify?.showNotification?.(msg, false);
  } catch {
    // best-effort
  }
}

/**
 * Entry point called by the app on song change and on startup. Decides whether
 * to auto-sync, dispatches to the backend, and injects the result. Safe to call
 * repeatedly on the same recording/version: a cache key prevents re-running.
 */
export async function autoSyncOnSongChange(): Promise<void> {
  const settings = getSettings();
  if (!settings.autoSync) return;

  const uri = currentTrackUri();
  if (!uri || uri.startsWith("spotify:local:")) return;
  const initialCacheKey = currentTrackCacheKey();
  if (!initialCacheKey) return;
  if (initialCacheKey === activeCacheKey) return; // debounce same recording/version
  activeCacheKey = initialCacheKey;

  // Only a TTML with the exact recording/version manifest is reusable. A raw
  // legacy URI entry without matching metadata is intentionally ignored.
  const existing = await getLocalTtml(uri, initialCacheKey);
  if (existing) {
    syncedKeys.add(initialCacheKey);
    if (failedKeys.has(initialCacheKey)) {
      // A previous failure was recovered externally; clear it.
      failedKeys.delete(initialCacheKey);
    }
    return;
  }

  // Give Spicy Lyrics a moment to fetch its lyrics before we inspect state.
  for (const delay of [800, 1800, 3500, 6000]) {
    await sleep(delay);
    if (currentTrackUri() !== uri) return;   // track changed while we waited
    const cur = await getCurrentLyricsAsync(uri);
    if (cur.level === "syllable") {
      syncedKeys.add(initialCacheKey);
      return;                                // already word-level
    }
    if (cur.level === "none" && cur.uri === uri) {
      break;                                  // authoritative no-lyrics sentinel
    }
    if (cur.level !== "none") break;          // got Static or Line: enough signal
  }

  const currentCacheKey = currentTrackCacheKey() ?? initialCacheKey;
  if (syncedKeys.has(currentCacheKey) || failedKeys.has(currentCacheKey)) return;

  const cur = await getCurrentLyricsAsync(uri);
  const level = cur.level;

  // Only act for the three deficient levels: none / static / line. The pill
  // takes over if auto-sync is off; here we drive the whole thing ourselves.
  if (level === "syllable") return;

  const trackContext = currentTrackContext(level, cur.data);
  if (!trackContext.title || !trackContext.artists?.length) {
    // Metadata is the search key. Do not mark this as a permanent failure:
    // Spotify can emit songchange before the item metadata is hydrated. The
    // NPV card used to trigger another lyrics lifecycle event, but Spicy
    // Lyrics 6.2.4 may hide that card for tracks without lyrics. Retry from
    // the player state instead of relying on the card to re-enter this path.
    activeCacheKey = null;
    failedKeys.delete(initialCacheKey);
    retryAfterMetadataHydrates(uri);
    return;
  }
  clearMetadataRetry(uri);
  const durationMs = currentTrackDurationMs();
  // Forward the existing lyrics text for both static and line levels so the
  // backend can align it against the audio rather than re-transcribing (ASR
  // is less accurate than what the provider already fetched).
  const lyrics = (level === "static" || level === "line") ? lyricsToPlainText(cur.data) : null;
  const sentences = level === "line" ? lineToSentences(cur.data) : null;

  toast("info", `TTML Sync: ${labelForLevel(level)} — downloading & syncing from YouTube Music…`);

  const result = await runSync(settings, null, durationMs, lyrics, sentences, uri, trackContext);
  const completedCacheKey = trackCacheKey(trackContext);
  activeCacheKey = completedCacheKey;
  if (result.ttml && result.status === "completed") {
    if (settings.persistence === "persistent") {
      await putLocalTtml(
        uri,
        result.ttml!,
        completedCacheKey,
        settings.clientPlaybackOffsetMs,
      );
    }
    refreshSpicyLyrics(uri);
    syncedKeys.add(completedCacheKey);
    failedKeys.delete(completedCacheKey);
    const extra = result.notes.length ? " " + result.notes.join(" ") : "";
    const degraded = result.degraded.length ? ` (degraded: ${result.degraded.join(", ")})` : "";
    toast("success", `TTML Sync: word-level lyrics ready${degraded}${extra}`);
  } else {
    failedKeys.add(completedCacheKey);
    toast("error", `TTML Sync: failed — ${result.error ?? "unknown reason"}. Click the pill to retry manually.`);
  }
}

async function runSync(
  settings: Settings,
  query: string | null,
  durationMs: number | null,
  lyrics: string | null,
  sentences: string | null,
  _uri: string,
  trackContext: TrackContext,
): Promise<ProcessResult> {
  return processFromSearch(settings, query, durationMs, lyrics, sentences, undefined, undefined, trackContext);
}

function labelForLevel(level: SyncLevel): string {
  if (level === "none") return "no lyrics found";
  if (level === "static") return "unsynced lyrics";
  if (level === "line") return "line-level lyrics";
  return "word-level lyrics";
}

export function autoSyncStatus(uri: string): "synced" | "failed" | "idle" {
  if (currentTrackUri() !== uri) return "idle";
  const key = currentTrackCacheKey();
  if (key && syncedKeys.has(key)) return "synced";
  if (key && failedKeys.has(key)) return "failed";
  return "idle";
}

/** Forget the auto-sync outcome cache so a track can be retried. */
export function retrySync(uri: string) {
  if (currentTrackUri() !== uri) return;
  const key = currentTrackCacheKey();
  if (key) {
    syncedKeys.delete(key);
    failedKeys.delete(key);
  }
  activeCacheKey = null;
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

function retryAfterMetadataHydrates(uri: string): void {
  if (metadataRetryTimers.has(uri)) return;
  const timer = setTimeout(() => {
    metadataRetryTimers.delete(uri);
    if (currentTrackUri() === uri) void autoSyncOnSongChange();
  }, 1000);
  metadataRetryTimers.set(uri, timer);
}

function clearMetadataRetry(uri: string): void {
  const timer = metadataRetryTimers.get(uri);
  if (timer === undefined) return;
  clearTimeout(timer);
  metadataRetryTimers.delete(uri);
}
