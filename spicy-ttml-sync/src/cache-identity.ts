import type { TrackContext } from "./backend";

/**
 * Version labels shared by the browser cache and backend identity gate.
 * Spotify often exposes these only in the title or album name, so derive them
 * when a client does not provide explicit labels.
 */
export function versionTagsForTrack(title?: string, album?: string): string[] {
  const text = `${title ?? ""} ${album ?? ""}`.toLowerCase();
  const tags: string[] = [];
  const has = (...patterns: RegExp[]) => patterns.some((pattern) => pattern.test(text));
  if (has(/\blive\b/, /\bconcert\b/, /\bsession\b/)) tags.push("live");
  if (has(/\bremix\b/, /\bmix\b/, /\bedit\b/)) tags.push("remix");
  if (has(/\bacoustic\b/, /\bunplugged\b/)) tags.push("acoustic");
  if (has(/\binstrumental\b/)) tags.push("instrumental");
  if (has(/\bkaraoke\b/)) tags.push("karaoke");
  if (has(/\bcover\b/)) tags.push("cover");
  if (has(/\bdemo\b/)) tags.push("demo");
  if (has(/\bremaster(?:ed)?\b/)) tags.push("remaster");
  if (has(/\bradio[ -]?edit\b/, /\bradio[ -]?version\b/, /\bsingle[ -]?edit\b/)) {
    tags.push("radio_edit");
  }
  // Keep these labels distinct. Explicit and clean recordings can share a
  // Spotify URI while carrying different audio and lyrics, so collapsing them
  // would make the browser cache return the wrong TTML.
  if (has(/\bexplicit\b/)) tags.push("explicit");
  if (has(/\bclean\b/)) tags.push("clean");
  if (has(/\bcensored\b/)) tags.push("censored");
  return [...new Set(tags)].sort();
}

function normalise(value?: string | null): string | null {
  const out = (value ?? "").trim().toLowerCase().replace(/\s+/g, " ");
  return out || null;
}

/**
 * Build the stable browser-side cache identity for one Spotify recording.
 * Lyrics text and line timings are deliberately not included here. The
 * backend's result key handles those inputs separately, while the IndexedDB
 * entry only needs to reject a different recording/version for the same URI.
 */
export function trackCacheKey(context: Pick<TrackContext, "spotifyUri" | "spotifyId" | "title" | "artists" | "album" | "durationMs" | "isrc" | "versionTags">): string {
  const explicit = (context.versionTags ?? [])
    .map((tag) => normalise(tag))
    .filter((tag): tag is string => Boolean(tag));
  const payload = {
    schema: 3,
    spotifyUri: normalise(context.spotifyUri),
    spotifyId: normalise(context.spotifyId),
    title: normalise(context.title),
    artists: (context.artists ?? []).map((artist) => normalise(artist)).filter((artist): artist is string => Boolean(artist)),
    album: normalise(context.album),
    durationMs: typeof context.durationMs === "number" ? Math.round(context.durationMs) : null,
    isrc: normalise(context.isrc),
    versionTags: [...new Set(explicit.length ? explicit : versionTagsForTrack(context.title, context.album))].sort(),
  };
  return `ttml-cache-v3:${JSON.stringify(payload)}`;
}
