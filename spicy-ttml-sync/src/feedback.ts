import { ProcessResult, TrackContext } from "./backend";
import { Settings } from "./settings";

export interface CorrectionEvent {
  opted_in: true;
  event: "presentation_correction";
  track_uri?: string;
  source_line_index?: number;
  note: string;
  offset_ms: number;
  confidence?: number;
  uncertainty_ms?: number;
  source_line_count?: number;
  degraded?: string[];
  created_at_ms: number;
  context?: TrackContext;
}

const LOCAL_KEY = "TTMLSync.CorrectionQueue";

function queueLocally(event: CorrectionEvent): void {
  try {
    const raw = localStorage.getItem(LOCAL_KEY);
    const queue = raw ? JSON.parse(raw) : [];
    const entries = Array.isArray(queue) ? queue : [];
    entries.push(event);
    localStorage.setItem(LOCAL_KEY, JSON.stringify(entries.slice(-100)));
  } catch {
    // Storage is best effort and never blocks playback.
  }
}

/** Build a correction event without collecting anything implicitly. */
export function makeCorrectionEvent(
  settings: Settings,
  trackUri: string | undefined,
  note: string,
  result: ProcessResult,
  context?: TrackContext,
  sourceLineIndex?: number,
): CorrectionEvent | null {
  if (!settings.captureCorrections || !note.trim()) return null;
  const event: CorrectionEvent = {
    opted_in: true,
    event: "presentation_correction",
    track_uri: trackUri,
    source_line_index: sourceLineIndex,
    note: note.trim().slice(0, 1000),
    offset_ms: settings.clientPlaybackOffsetMs,
    confidence: result.confidence?.confidence,
    uncertainty_ms: result.confidence?.uncertaintyMs,
    source_line_count: result.provenance?.sourceLineCount,
    degraded: result.degraded,
    created_at_ms: Date.now(),
    context,
  };
  return event;
}

/** Submit only an explicitly opted-in correction, with a local queue fallback. */
export async function submitCorrection(
  settings: Settings,
  event: CorrectionEvent | null,
): Promise<boolean> {
  if (!settings.captureCorrections || !event) return false;
  try {
    const base = settings.backendUrl.replace(/\/+$/, "");
    const response = await fetch(`${base}/api/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(event),
    });
    if (response.ok) return true;
  } catch {
    // Queue locally when the backend is offline.
  }
  queueLocally(event);
  return true;
}
