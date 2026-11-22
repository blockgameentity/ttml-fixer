// Client for the TTML Fixer backend (see ../backend/). The backend processes
// audio asynchronously: POST /api/upload starts a job, GET /api/status/{id}
// returns a processing status, and GET /api/download/{id} returns the TTML.
//
// Three input modes map to three sync levels:
//   * audio only                -> transcribe + alignment + TTML
//   * audio + unsynced lyrics   -> align words to audio + TTML
//   * audio + sentence timings  -> refine sentence timings to word-level + TTML

import { Settings, authHeaders } from "./settings";
import { CLIENT_JOB_TIMEOUT_MS, randomStatusPollDelay, sleep } from "./polling";

export interface ProcessResult {
  /** The finished TTML document, or null on failure. */
  ttml: string | null;
  /** Job status from the backend, e.g. "completed" or "failed". */
  status: string;
  /** Human-friendly error message, if any. */
  error: string | null;
  /** Per-stage degraded flags (e.g. ["transcription"]). */
  degraded: string[];
  /** Human-readable input notes from the backend (e.g. unsung lines). */
  notes: string[];
  /** Optional confidence/provenance sidecar returned by newer backends. */
  confidence?: TimingConfidenceSummary;
  provenance?: TimingProvenance;
}

export interface LyricSourceLine {
  text: string;
  /** Zero-based index in the original source lyric payload. */
  index: number;
  startMs?: number;
  endMs?: number;
  vocalist?: "lead" | "background" | "unknown";
}

export interface TimingConfidenceSummary {
  confidence?: number;
  confidenceLevel?: "high" | "medium" | "low" | "unknown";
  confidence_level?: "high" | "medium" | "low" | "unknown";
  uncertaintyMs?: number;
  uncertainty_ms?: number;
  uncertainWords?: number;
  uncertain_words?: number;
  sourceExperts?: string[];
  source_experts?: string[];
  degraded?: string[];
}

export interface TimingProvenance {
  provider?: string;
  lyricsLevel?: TrackContext["lyricsLevel"];
  sourceLineCount?: number;
  source_line_count?: number;
  sourceLines?: LyricSourceLine[];
  source_lines?: LyricSourceLine[];
  sourceLinesPreserved?: boolean;
  source_lines_preserved?: boolean;
  sourceLinesActionable?: boolean;
  source_lines_actionable?: boolean;
}

export interface TrackContext {
  spotifyUri?: string;
  spotifyId?: string;
  title?: string;
  artists?: string[];
  album?: string;
  albumArtist?: string;
  durationMs?: number;
  discNumber?: number;
  trackNumber?: number;
  isrc?: string;
  /** Explicit recording-version labels, e.g. live, remix, remaster. */
  versionTags?: string[];
  explicit?: boolean;
  lyricsLevel?: "none" | "static" | "line" | "syllable";
  locale?: string;
  /** Existing line/static lyrics as observed by the presentation layer. */
  sourceLines?: LyricSourceLine[];
  /** Presentation-only offset for this client/device. Never bake into TTML. */
  clientPlaybackOffsetMs?: number;
  provenance?: TimingProvenance;
}

interface UploadResponse {
  id: string;
  message: string;
}

interface StatusResponse {
  id: string;
  status: string;
  ttml_content?: string | null;
  degraded?: string[];
  notes?: string[];
  error?: string | null;
  confidence?: TimingConfidenceSummary;
  provenance?: TimingProvenance;
}

export async function processAudio(
  settings: Settings,
  audioFile: File,
  lyrics: string | null,
  sentences: string | null,
  onProgress?: (stage: string) => void,
  signal?: AbortSignal,
  trackContext?: TrackContext,
): Promise<ProcessResult> {
  const base = settings.backendUrl.replace(/\/+$/, "");

  const form = new FormData();
  form.append("file", audioFile);
  if (lyrics && lyrics.trim().length > 0) form.append("lyrics", lyrics);
  if (sentences) form.append("sentences", sentences);
  if (trackContext) form.append("track_context", JSON.stringify(trackContext));

  onProgress?.("Uploading audio…");
  const up = await fetch(`${base}/api/upload`, {
    method: "POST",
    headers: authHeaders(settings),
    body: form,
    signal,
  });
  if (!up.ok) {
    const text = await up.text().catch(() => "");
    return { ttml: null, status: "failed", error: `Upload failed (${up.status}): ${text.slice(0, 200)}`, degraded: [], notes: [] };
  }
  return pollUntilDone(base, (await up.json()).id, settings, onProgress, signal);
}

/**
 * Send the current track metadata to the backend, which searches YouTube Music
 * and downloads the matching audio with yt-dlp. No audio file upload needed.
 * ``query`` remains a free-text fallback for older callers without metadata.
 */
export async function processFromSearch(
  settings: Settings,
  query: string | null,
  durationMs: number | null,
  lyrics: string | null,
  sentences: string | null,
  onProgress?: (stage: string) => void,
  signal?: AbortSignal,
  trackContext?: TrackContext,
): Promise<ProcessResult> {
  const base = settings.backendUrl.replace(/\/+$/, "");
  onProgress?.("Downloading from YouTube Music…");
  const body: any = {
    title: trackContext?.title,
    artist: trackContext?.artists?.[0],
    artists: trackContext?.artists,
    album: trackContext?.album,
    duration_ms: durationMs ?? trackContext?.durationMs,
    spotify_uri: trackContext?.spotifyUri,
  };
  if (trackContext?.versionTags?.length) body.versionTags = trackContext.versionTags;
  // Keep the old query only as a compatibility fallback. New requests use the
  // metadata above and never send a Spotify URL to the backend.
  if (!trackContext?.title && query) body.query = query;
  if (lyrics && lyrics.trim().length > 0) body.lyrics = lyrics;
  if (sentences) body.sentences = JSON.parse(sentences);
  if (trackContext) body.track_context = trackContext;
  const up = await fetch(`${base}/api/sync-from-search`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders(settings) },
    body: JSON.stringify(body),
    signal,
  });
  if (!up.ok) {
    const text = await up.text().catch(() => "");
    return { ttml: null, status: "failed", error: `Sync request failed (${up.status}): ${text.slice(0, 200)}`, degraded: [], notes: [] };
  }
  return pollUntilDone(base, (await up.json()).id, settings, onProgress, signal);
}

async function pollUntilDone(
  base: string,
  jobId: string,
  settings: Settings,
  onProgress?: (s: string) => void,
  signal?: AbortSignal,
): Promise<ProcessResult> {
  const started = Date.now();
  const deadline = started + CLIENT_JOB_TIMEOUT_MS;
  const jobPath = encodeURIComponent(jobId);
  let lastStage = "";
  for (;;) {
    if (signal?.aborted) {
      return { ttml: null, status: "aborted", error: "Cancelled", degraded: [], notes: [] };
    }
    await sleep(randomStatusPollDelay(), signal);
    if (Date.now() > deadline) {
      return { ttml: null, status: "failed", error: "Timed out waiting for the backend", degraded: [], notes: [] };
    }
    const r = await fetch(`${base}/api/status/${jobPath}`, {
      headers: authHeaders(settings),
      signal,
    });
    if (!r.ok) continue;
    const st = (await r.json()) as StatusResponse;
    if (st.status !== lastStage) {
      lastStage = st.status;
      onProgress?.(labelForStatus(st.status));
    }
    if (st.status === "completed") {
      const ttml = await downloadTtml(base, jobPath, settings, signal);
      return { ttml, status: "completed", error: null, degraded: st.degraded ?? [], notes: st.notes ?? [], confidence: normalizeConfidence(st.confidence), provenance: normalizeProvenance(st.provenance) };
    }
    if (st.status === "failed") {
      return { ttml: null, status: "failed", error: st.error ?? "Backend failed", degraded: st.degraded ?? [], notes: st.notes ?? [], confidence: normalizeConfidence(st.confidence), provenance: normalizeProvenance(st.provenance) };
    }
  }
}

async function downloadTtml(
  base: string,
  jobPath: string,
  settings: Settings,
  signal?: AbortSignal,
): Promise<string | null> {
  const r = await fetch(`${base}/api/download/${jobPath}`, {
    headers: authHeaders(settings),
    signal,
  });
  if (!r.ok) return null;
  return await r.text();
}

function labelForStatus(status: string): string {
  switch (status) {
    case "pending": return "Queued…";
    case "downloading": return "Downloading from YouTube Music…";
    case "transcribing": return "Transcribing audio…";
    case "aligning": return "Aligning words…";
    case "formatting": return "Formatting TTML…";
    default: return status;
  }
}

function normalizeConfidence(raw?: TimingConfidenceSummary): TimingConfidenceSummary | undefined {
  if (!raw) return undefined;
  return {
    ...raw,
    confidenceLevel: raw.confidenceLevel ?? raw.confidence_level,
    uncertaintyMs: raw.uncertaintyMs ?? raw.uncertainty_ms,
    uncertainWords: raw.uncertainWords ?? raw.uncertain_words,
    sourceExperts: raw.sourceExperts ?? raw.source_experts,
  };
}

function normalizeProvenance(raw?: TimingProvenance): TimingProvenance | undefined {
  if (!raw) return undefined;
  return {
    ...raw,
    sourceLineCount: raw.sourceLineCount ?? raw.source_line_count,
    sourceLinesPreserved: raw.sourceLinesPreserved ?? raw.source_lines_preserved,
    sourceLinesActionable: raw.sourceLinesActionable ?? raw.source_lines_actionable,
  };
}
