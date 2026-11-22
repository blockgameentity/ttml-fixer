// Detect the sync level of the lyrics Spicy Lyrics currently has loaded for a
// given track URI.
//
// Spicy Lyrics v2+ stores its fetched lyrics in a nanostores atom
// (`$currentLyricsData`) and a Cache API store (`SpicyLyrics_LyricsStore_g1`).
// Older versions used localStorage directly. We try all three sources:
//
//   1. localStorage key "SpicyLyrics_LyricsData" (legacy compat)
//   2. Any localStorage key containing "LyricsData" (legacy scan)
//   3. Cache API store "SpicyLyrics_LyricsStore_g1" (modern path)
//
// The sync level is determined by the data's .Type field:
//   "Syllable" with per-syllable timing → word-level (karaoke)
//   "Syllable" without per-syllable timing → line-level
//   "Line" → line-level
//   "Static" → unsynced text
//   "NO_LYRICS:<uri>" sentinel → none
//
// We do not depend on Spicy Lyrics' internal modules.

export type SyncLevel = "none" | "static" | "line" | "syllable";

/** Spicy Lyrics' persisted lyric data key (current track). */
const SL_LYRICS_KEY = "SpicyLyrics_LyricsData";

/** Spicy Lyrics' "no lyrics found" sentinel, e.g. `NO_LYRICS:spotify:track:...`. */
const NO_LYRICS_PREFIX = "NO_LYRICS:";

export interface CurrentLyrics {
  level: SyncLevel;
  /** The URI the loaded lyrics are for, useful to verify it matches. */
  uri: string | null;
  /** Parsed lyric object if available (e.g. for forwarding to the backend). */
  data: any | null;
}

export interface PreservedSourceLine {
  text: string;
  index: number;
  startMs?: number;
  endMs?: number;
  vocalist?: "lead" | "background" | "unknown";
}

function findSlDataValue(): string | null {
  // nanostores persist with the key directly; older versions may write a JSON
  // envelope. Try direct first, then scan localStorage for a likely entry.
  const direct = localStorage.getItem(SL_LYRICS_KEY);
  if (direct != null) return direct;
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (k && k.includes("LyricsData")) {
      const v = localStorage.getItem(k);
      if (v && (v.startsWith(NO_LYRICS_PREFIX) || v.startsWith("{"))) return v;
    }
  }
  return null;
}

export function getCurrentLyrics(expectedUri?: string): CurrentLyrics {
  const raw = findSlDataValue();
  if (raw == null) return { level: "none", uri: null, data: null };
  if (raw.startsWith(NO_LYRICS_PREFIX)) {
    const uri = raw.slice(NO_LYRICS_PREFIX.length);
    return { level: "none", uri, data: null };
  }
  try {
    const data = JSON.parse(raw);
    const uri = data?.uri ?? null;
    if (expectedUri && uri && uri !== expectedUri) {
      return { level: "none", uri, data: null };
    }
    const type: string | undefined = data?.Type;
    // Word-by-word karaoke lyrics carry Syllables with per-syllable timing.
    if (type === "Syllable" && hasSyllableTimings(data)) {
      return { level: "syllable", uri, data };
    }
    if (type === "Line" || (type === "Syllable" && !hasSyllableTimings(data))) {
      return { level: "line", uri, data };
    }
    if (type === "Static") {
      return { level: "static", uri, data };
    }
    // Unknown structure: treat as none and let the backend decide.
    return { level: "none", uri, data };
  } catch {
    return { level: "none", uri: null, data: null };
  }
}

function hasSyllableTimings(data: any): boolean {
  const groups: any[] = Array.isArray(data?.Content) ? data.Content : [];
  return groups.some((g) => {
    const lead = g?.Lead;
    if (!lead) return false;
    const syllables: any[] = Array.isArray(lead.Syllables) ? lead.Syllables : [];
    if (syllables.length === 0) return false;
    const timedSyllables = syllables.filter(
      (syllable) => typeof syllable?.StartTime === "number" && syllable.StartTime > 0,
    );
    if (timedSyllables.length === 0) return false;

    // Spicy Lyrics can parse a Word-timing document that only has line-level
    // <p> timings into one fallback syllable per line. That syllable repeats
    // the lead group's bounds, so it is not independent word timing. A real
    // word-level line normally has multiple spans or a syllable boundary that
    // differs from the containing line.
    if (syllables.length > 1) return true;
    const syllable = syllables[0];
    if (typeof syllable?.StartTime !== "number" || syllable.StartTime <= 0) {
      return false;
    }
    const sameStart =
      typeof lead.StartTime === "number" &&
      Math.abs(syllable.StartTime - lead.StartTime) < 0.001;
    const sameEnd =
      typeof syllable?.EndTime === "number" &&
      typeof lead.EndTime === "number" &&
      Math.abs(syllable.EndTime - lead.EndTime) < 0.001;
    return !(sameStart && sameEnd);
  });
}

/**
 * Extract plain lyrics text from each sync level, used to feed the backend
 * `/api/upload` `lyrics` field without needing a separate file.
 */
export function lyricsToPlainText(data: any): string | null {
  if (!data || typeof data !== "object") return null;
  if (data.Type === "Static" && Array.isArray(data.Lines)) {
    return data.Lines.map((l: any) => l?.Text ?? "").join("\n").trim() || null;
  }
  if (data.Type === "Line" && Array.isArray(data.Content)) {
    return data.Content.map((g: any) => g?.Text ?? "").join("\n").trim() || null;
  }
  if (data.Type === "Syllable" && Array.isArray(data.Content)) {
    // Reconstruct words per line. Background vocals are ignored for alignment.
    return data.Content
      .filter((g: any) => g?.Type === "Vocal" && g?.Lead)
      .map((g: any) => {
        const syllables: any[] = Array.isArray(g.Lead.Syllables) ? g.Lead.Syllables : [];
        return syllables
          .map((s, i) => {
            const prefix = i > 0 && !s.IsPartOfWord ? " " : "";
            return prefix + (s.Text ?? "");
          })
          .join("");
      })
      .join("\n")
      .trim() || null;
  }
  return null;
}

/** Preserve provider/source lyric lines before plain-text conversion. */
export function lyricSourceLines(data: any): PreservedSourceLine[] {
  if (!data || typeof data !== "object") return [];
  if (data.Type === "Static" && Array.isArray(data.Lines)) {
    return data.Lines
      .map((l: any, index: number) => ({ text: String(l?.Text ?? ""), index, vocalist: "lead" as const }))
      .filter((l: PreservedSourceLine) => l.text.trim().length > 0);
  }
  if ((data.Type === "Line" || data.Type === "Syllable") && Array.isArray(data.Content)) {
    return data.Content
      .map((g: any, index: number) => ({ g, index }))
      .filter(({ g }: { g: any }) => data.Type !== "Syllable" || (g?.Type === "Vocal" && g?.Lead))
      .map(({ g, index }: { g: any; index: number }) => {
        const out: PreservedSourceLine = {
          text: sourceLineText(data.Type, g),
          index,
          vocalist: g?.Lead ? "lead" : "unknown",
        };
        if (typeof g?.StartTime === "number") out.startMs = Math.round(g.StartTime * 1000);
        if (typeof g?.EndTime === "number") out.endMs = Math.round(g.EndTime * 1000);
        return out;
      })
      .filter((l: PreservedSourceLine) => l.text.trim().length > 0);
  }
  return [];
}

function sourceLineText(type: string | undefined, g: any): string {
  if (g?.Text) return String(g.Text);
  if (type === "Syllable" && g?.Lead?.Syllables) {
    const syllables: any[] = Array.isArray(g.Lead.Syllables) ? g.Lead.Syllables : [];
    return syllables
      .map((s, i) => {
        const prefix = i > 0 && !s.IsPartOfWord ? " " : "";
        return prefix + (s.Text ?? "");
      })
      .join("");
  }
  return "";
}

/**
 * Extract line-level timings from lyrics data, for the backend's `sentences`
 * parameter (refining to word-level without transcribing).
 *
 * Handles two shapes Spicy Lyrics may report for line-level data:
 *   - `Type: "Line"` → Content[].Text / StartTime / EndTime
 *   - `Type: "Syllable"` with no independent per-syllable timing → Content
 *     items have line-level StartTime/EndTime and may contain one fallback
 *     syllable that repeats those same bounds. The full line text is
 *     reconstructed from the syllables.
 */
export function lineToSentences(data: any): string | null {
  if (!data || !Array.isArray(data.Content)) return null;
  const type: string | undefined = data.Type;
  if (type !== "Line" && type !== "Syllable") return null;
  // Require at least some timing signal on Content items
  const hasTiming = data.Content.some(
    (g: any) => typeof g?.StartTime === "number" && g.StartTime > 0,
  );
  if (!hasTiming) return null;
  const out = data.Content.map((g: any) => {
    const start = Math.round(((g?.StartTime ?? 0) as number) * 1000);
    const end = Math.round(((g?.EndTime ?? start) as number) * 1000);
    // Syllable-type data may not have .Text on the group; reconstruct it.
    let text: string;
    if (g?.Text) {
      text = g.Text;
    } else if (type === "Syllable" && g?.Lead?.Syllables) {
      const syllables: any[] = Array.isArray(g.Lead.Syllables) ? g.Lead.Syllables : [];
      text = syllables
        .map((s, i) => {
          const prefix = i > 0 && !s.IsPartOfWord ? " " : "";
          return prefix + (s.Text ?? "");
        })
        .join("");
    } else {
      text = "";
    }
    return JSON.stringify({ text, start_ms: start, end_ms: end });
  });
  return "[" + out.join(",") + "]";
}

// ---------------------------------------------------------------------------
// Cache API reader — modern Spicy Lyrics stores its lyrics in a Cache API
// store named "SpicyLyrics_LyricsStore_g1" (an ExpireStore wrapper).
// ---------------------------------------------------------------------------

/** Spicy Lyrics' Cache API store name for lyrics data. */
const SL_CACHE_STORE = "SpicyLyrics_LyricsStore_g1";
/**
 * Accepted CacheVersion values in Spicy Lyrics' ExpireStore items.
 * The upstream store stayed named "SpicyLyrics_LyricsStore_g1" while its
 * envelope version kept moving: 6.4.70 still writes `CacheVersion: 6`. Every version
 * shares the same `{ ExpiresAt, CacheVersion, Content }` shape, so accept the
 * whole range an installed cache can hold: an older cache must not look like a
 * missing-lyrics result after the extension updates. The shape checks in
 * `getCurrentLyricsAsync` still reject content that is not recognisable lyrics.
 */
const SL_CACHE_VERSIONS = [1, 2, 3, 4, 5, 6];

/**
 * Read lyrics data from Spicy Lyrics' Cache API store.
 *
 * Returns a plain lyrics object (the same shape as `getCurrentLyrics().data`)
 * or null if the track is not cached or the cache entry has expired.
 */
async function readFromLyricsCache(uri: string): Promise<any | null> {
  try {
    const trackId = uri.split(":")[2];
    if (!trackId) return null;
    const cache = await caches.open(SL_CACHE_STORE);
    const response = await cache.match(`/${trackId}`);
    if (!response) return null;
    const wrapped = await response.json() as {
      CacheVersion?: number;
      ExpiresAt?: number;
      Content?: any;
    };
    if (
      !wrapped ||
      typeof wrapped.CacheVersion !== "number" ||
      !SL_CACHE_VERSIONS.includes(wrapped.CacheVersion)
    ) {
      return null;
    }
    if (typeof wrapped.ExpiresAt === "number" && wrapped.ExpiresAt < Date.now()) return null;
    const content = wrapped.Content;
    // Missing-lyrics entries are stored as the string sentinel rather than a
    // lyrics object. Preserve that value so callers can distinguish an
    // authoritative no-lyrics result from an empty cache.
    if (typeof content === "string") return content;
    if (!content || typeof content !== "object") return null;
    return content;
  } catch {
    return null;
  }
}

/**
 * Async version of `getCurrentLyrics` that also probes Spicy Lyrics' Cache
 * API store when the fast sync path finds nothing.
 *
 * Use this in async contexts (auto-sync, delay loops). The fast sync call
 * (`getCurrentLyrics`) always runs first to avoid unnecessary cache reads.
 */
export async function getCurrentLyricsAsync(expectedUri?: string): Promise<CurrentLyrics> {
  // Fast path: try localStorage (legacy) first.
  const sync = getCurrentLyrics(expectedUri);
  if (sync.level !== "none") return sync;

  // Fallback: probe the Cache API store.
  if (!expectedUri) return sync;
  const cached = await readFromLyricsCache(expectedUri);
  if (!cached) return sync;

  // Run the same detection logic against the cached data.
  const uri = cached?.uri ?? expectedUri;
  const type: string | undefined = cached?.Type;
  const data = cached;

  if (type === "Syllable" && data && hasSyllableTimings(data)) {
    return { level: "syllable", uri, data };
  }
  if (type === "Line" || (type === "Syllable" && data && !hasSyllableTimings(data))) {
    return { level: "line", uri, data };
  }
  if (type === "Static") {
    return { level: "static", uri, data };
  }
  // NO_LYRICS sentinel — the cache stores these as the sentinel string.
  if (typeof cached === "string" && cached.startsWith(NO_LYRICS_PREFIX)) {
    return { level: "none", uri, data: null };
  }
  return sync;
}
