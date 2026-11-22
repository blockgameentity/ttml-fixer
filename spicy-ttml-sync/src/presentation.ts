// Pure presentation helpers. Acoustic/backend timestamps remain canonical; only
// the client-side copy injected into Spicy Lyrics receives playback compensation.

export type PresentationEvaluationEvent =
  | "rendered"
  | "correction_submitted"
  | "correction_skipped";

export interface PresentationEvaluation {
  event: PresentationEvaluationEvent;
  trackUri?: string;
  offsetMs: number;
  confidence?: number;
  uncertaintyMs?: number;
  sourceLineCount?: number;
  degraded?: string[];
  timestampMs: number;
  metadata?: Record<string, unknown>;
}

export type PresentationEvaluationHook = (event: PresentationEvaluation) => void;

let evaluationHook: PresentationEvaluationHook | null = null;

/** Install an optional host-provided evaluator. No telemetry is sent by default. */
export function setPresentationEvaluationHook(hook: PresentationEvaluationHook | null): void {
  evaluationHook = hook;
}

/** Emit a local evaluation event when a host explicitly installed a hook. */
export function emitPresentationEvaluation(
  event: Omit<PresentationEvaluation, "timestampMs">,
): void {
  if (!evaluationHook) return;
  try {
    evaluationHook({ ...event, timestampMs: Date.now() });
  } catch {
    // A presentation evaluator must never break playback or lyric injection.
  }
}

function shiftedMilliseconds(value: string, offsetMs: number): number | null {
  const match = value.match(/^(-?\d+(?:\.\d+)?)ms$/i);
  if (!match) return null;
  return Math.max(0, Math.round(Number(match[1]) + offsetMs));
}

/**
 * Shift generated TTML for this client only.
 *
 * This intentionally operates on a copy at the injection boundary. Backend
 * results and persisted provenance keep canonical timestamps, so changing a
 * device offset never corrupts alignment evidence or future evaluations.
 */
export function applyPlaybackOffset(ttml: string, offsetMs: number): string {
  if (!ttml || !Number.isFinite(offsetMs) || offsetMs === 0) return ttml;
  return ttml.replace(/<(p|span)\b[^>]*>/gi, (tag: string) => {
    const beginMatch = tag.match(/\bbegin="([^"]+)"/i);
    const endMatch = tag.match(/\bend="([^"]+)"/i);
    if (!beginMatch || !endMatch) return tag;
    const begin = shiftedMilliseconds(beginMatch[1], offsetMs);
    const end = shiftedMilliseconds(endMatch[1], offsetMs);
    if (begin === null || end === null) return tag;
    const safeEnd = Math.max(begin + 1, end);
    return tag
      .replace(beginMatch[0], `begin="${begin}ms"`)
      .replace(endMatch[0], `end="${safeEnd}ms"`);
  });
}
