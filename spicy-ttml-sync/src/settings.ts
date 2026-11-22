// Persistent local settings (localStorage-backed) for the TTML Sync extension.
// All values have safe defaults so the extension works before the user opens
// the settings panel.
//
// The default backend is the local one. Point the extension at a remote
// deployment deliberately: a public backend also needs an API token, and the
// extension never sends one anywhere else.

const NS = "TTMLSync.";

/** Default backend: the local Compose/`uv run` listener, never a third party. */
export const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";

export interface Settings {
  /** Base URL of the running TTML Fixer backend. */
  backendUrl: string;
  /**
   * Bearer token for a backend running with TTML_FIXER_PUBLIC_INSTANCE=true.
   * Empty means "no Authorization header", which is what local mode expects.
   */
  apiToken: string;
  /**
   * "persistent" stores the generated TTML in Spicy Lyrics' local DB, so the
   * sync survives restarts. "temporary" only applies it to the current song
   * and is discarded on refresh.
   */
  persistence: "persistent" | "temporary";
  /**
   * When true, the extension automatically downloads and syncs lyrics through
   * the backend whenever Spicy Lyrics reports missing, unsynced, or line-level
   * lyrics — no user interaction needed. The inline pill only appears as a
   * fallback when auto-sync fails or is disabled.
   */
  autoSync: boolean;
  /**
   * When true, prompt with an inline pill (auto-detect only) instead of
   * running the sync automatically. Implied false when autoSync is true.
   */
  autoPrompt: boolean;
  /** Hide the inline "TTML Sync" pill in the now-playing bar. */
  hideInlinePrompt: boolean;
  /** Presentation-only playback compensation for this client/device. */
  clientPlaybackOffsetMs: number;
  /** Require explicit user opt-in before any correction is stored or sent. */
  captureCorrections: boolean;
}

export const DEFAULT_SETTINGS: Settings = {
  backendUrl: DEFAULT_BACKEND_URL,
  apiToken: "",
  persistence: "persistent",
  autoSync: true,
  autoPrompt: true,
  hideInlinePrompt: false,
  clientPlaybackOffsetMs: 0,
  captureCorrections: false,
};

function normalizeBackendUrl(value: unknown): string {
  if (typeof value !== "string") return DEFAULT_BACKEND_URL;
  const trimmed = value.trim().replace(/\/+$/, "");
  if (!trimmed) return DEFAULT_BACKEND_URL;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return DEFAULT_BACKEND_URL;
    }
    return trimmed;
  } catch {
    return DEFAULT_BACKEND_URL;
  }
}

function normalizeBoolean(value: unknown, fallback: boolean): boolean {
  return typeof value === "boolean" ? value : fallback;
}

export function getSettings(): Settings {
  const out: Settings = { ...DEFAULT_SETTINGS };
  for (const k of Object.keys(DEFAULT_SETTINGS) as (keyof Settings)[]) {
    const raw = localStorage.getItem(NS + k);
    if (raw == null) continue;
    try {
      (out as any)[k] = JSON.parse(raw);
    } catch {
      // ignore malformed entries
    }
  }
  out.backendUrl = normalizeBackendUrl(out.backendUrl);
  out.apiToken = typeof out.apiToken === "string" ? out.apiToken.trim() : "";
  out.persistence = out.persistence === "temporary" ? "temporary" : "persistent";
  out.autoSync = normalizeBoolean(out.autoSync, DEFAULT_SETTINGS.autoSync);
  out.autoPrompt = normalizeBoolean(out.autoPrompt, DEFAULT_SETTINGS.autoPrompt);
  out.hideInlinePrompt = normalizeBoolean(
    out.hideInlinePrompt,
    DEFAULT_SETTINGS.hideInlinePrompt,
  );
  if (typeof out.clientPlaybackOffsetMs !== "number" || !Number.isFinite(out.clientPlaybackOffsetMs)) {
    out.clientPlaybackOffsetMs = 0;
  }
  if (typeof out.captureCorrections !== "boolean") out.captureCorrections = false;
  return out;
}

export function setSetting<K extends keyof Settings>(key: K, value: Settings[K]) {
  localStorage.setItem(NS + key, JSON.stringify(value));
}

/**
 * Authorization headers for a backend request.
 *
 * An empty token means the backend is a local, unauthenticated instance, so no
 * header is sent at all. A missing/whitespace token never becomes a broken
 * `Bearer ` value that the backend would reject as invalid credentials.
 */
export function authHeaders(settings: Settings): Record<string, string> {
  const token = (settings.apiToken || "").trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
}
