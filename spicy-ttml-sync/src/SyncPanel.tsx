// The TTML Sync modal: a self-contained panel that lets the user pick a local
// audio file, optionally supply lyrics, and run the backend pipeline. The
// recommended mode is chosen automatically from the current sync level.
//
// Uses React via the global injected by Spicetify, so no bundler import.

import { Settings } from "./settings";
import { processAudio, processFromSearch, ProcessResult, TrackContext } from "./backend";
import { putLocalTtml, refreshSpicyLyrics } from "./inject";
import { trackCacheKey } from "./cache-identity";
import { makeCorrectionEvent, submitCorrection } from "./feedback";
import { emitPresentationEvaluation } from "./presentation";

/**
 * Modes the panel can run in. ``download`` is the recommended default: it
 * downloads the current Spotify track's audio from YouTube Music via yt-dlp
 * (run on the backend), verifies the duration, and aligns it -- with no local
 * audio file required. The other modes take a user-provided audio file.
 */
type Mode = "download" | "transcribe" | "align" | "refine";

interface PanelProps {
  settings: Settings;
  onClose: () => void;
  onOpenSettings: () => void;
  initialMode: Mode;
  initialLyrics: string;
  initialSentences: string;
  /** Preferred query for the download mode (the current Spotify track URL). */
  searchQuery: string;
  /** Expected duration in ms (from Spotify track metadata) for verification. */
  searchDurationMs: number | null;
  trackContext: TrackContext;
}

type State =
  | { kind: "idle" }
  | { kind: "running"; stage: string }
  | { kind: "done"; result: ProcessResult }
  | { kind: "error"; message: string };

export function SyncPanel(props: PanelProps) {
  const { useState } = React;

  const [mode, setMode] = useState<Mode>(props.initialMode);
  const [file, setFile] = useState<File | null>(null);
  const [lyrics, setLyrics] = useState<string>(props.initialLyrics);
  const [sentences] = useState<string>(props.initialSentences);
  const [state, setState] = useState<State>({ kind: "idle" });
  const [correctionNote, setCorrectionNote] = useState<string>("");
  const [correctionLine, setCorrectionLine] = useState<string>("");
  const [correctionState, setCorrectionState] = useState<"idle" | "sending" | "sent">("idle");
  const [abortController] = useState<AbortController>(() => new AbortController());

  const trackName = Spicetify.Player?.data?.item?.name ?? "current track";

  function currentSettings(): Settings {
    return props.settings;
  }

  function pickFile(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0] ?? null;
    setFile(f);
  }

  function describeMode(m: Mode): string {
    if (m === "download") return "Download from YouTube Music: backend fetches the audio (no local file needed) and verifies duration";
    if (m === "transcribe") return "Transcribe: backend writes lyrics from the local audio file";
    if (m === "align") return "Align: backend aligns your lyrics to the local audio word-by-word";
    return "Refine: backend upgrades the line timings to word-level using the local audio";
  }

  async function run() {
    if (mode !== "download" && !file) return;
    setState({ kind: "running", stage: "Starting…" });
    try {
      const lyricsArg = (mode === "align" || mode === "download") && lyrics.trim() ? lyrics : null;
      const sentencesArg = mode === "refine" && sentences ? sentences : null;
      const trackContext = { ...props.trackContext, clientPlaybackOffsetMs: props.settings.clientPlaybackOffsetMs };
      const activeSettings = currentSettings();
      const result =
        mode === "download"
          ? await processFromSearch(
              activeSettings,
              props.searchQuery,
              props.searchDurationMs,
              lyricsArg,
              sentencesArg,
              (stage) => setState({ kind: "running", stage }),
              abortController.signal,
              trackContext,
            )
          : await processAudio(
              activeSettings,
              file as File,
              lyricsArg,
              sentencesArg,
              (stage) => setState({ kind: "running", stage }),
              abortController.signal,
              trackContext,
            );
      if (!result.ttml) {
        setState({ kind: "error", message: result.error ?? "No TTML returned" });
        return;
      }
      const uri = Spicetify.Player?.data?.item?.uri ?? null;
      if (uri) {
        if (props.settings.persistence === "persistent") {
          await putLocalTtml(
            uri,
            result.ttml,
            trackCacheKey(trackContext),
            props.settings.clientPlaybackOffsetMs,
          );
        }
        refreshSpicyLyrics(uri);
      }
      setState({ kind: "done", result });
    } catch (e: any) {
      setState({ kind: "error", message: String(e?.message ?? e) });
    }
  }

  async function reportCorrection() {
    if (state.kind !== "done" || !props.settings.captureCorrections || !correctionNote.trim()) return;
    setCorrectionState("sending");
    const activeSettings = currentSettings();
    const correction = makeCorrectionEvent(
      activeSettings,
      Spicetify.Player?.data?.item?.uri,
      correctionNote,
      state.result,
      props.trackContext,
      correctionLine.trim() ? Number(correctionLine) : undefined,
    );
    const sent = await submitCorrection(
      activeSettings,
      correction,
    );
    if (sent) {
      setCorrectionState("sent");
      emitPresentationEvaluation({
        event: "correction_submitted",
        trackUri: Spicetify.Player?.data?.item?.uri,
        offsetMs: props.settings.clientPlaybackOffsetMs,
        confidence: state.result.confidence?.confidence,
        uncertaintyMs: state.result.confidence?.uncertaintyMs,
        sourceLineCount: state.result.provenance?.sourceLineCount,
        degraded: state.result.degraded,
      });
    }
  }

  function cancel() {
    abortController.abort();
    setState({ kind: "idle" });
  }

  const running = state.kind === "running";

  const styles = panelStyles();

  return (
    <div style={styles.overlay} onClick={props.onClose}>
      <div style={styles.card} onClick={(e: any) => e.stopPropagation()}>
        <div style={styles.header}>
          <div style={styles.title}>TTML Sync</div>
          <div style={styles.subtitle}>for {trackName}</div>
          <button style={styles.closeBtn} onClick={props.onClose} title="Close">×</button>
        </div>

        <ModeRow mode={mode} setMode={setMode} disabled={running} styles={styles} />

        <div style={styles.section}>
          {mode === "download" ? (
            <>
              <label style={styles.label}>Source</label>
              <div style={styles.hint}>
                The backend will search YouTube Music using the current title,
                artist, album, and duration, then download the best match via
                <code>yt-dlp</code> before aligning.
              </div>
              <div style={{ ...styles.hint, fontFamily: "monospace", marginTop: 6 }}>
                Track: {props.trackContext.title || "(unknown)"}
                {props.trackContext.artists?.length ? ` — ${props.trackContext.artists.join(", ")}` : ""}
                <br />
                Expected duration: {props.searchDurationMs ? `${(props.searchDurationMs / 1000).toFixed(1)}s` : "unknown"}
              </div>
            </>
          ) : (
            <>
              <label style={styles.label}>Audio file (local)</label>
              <label style={styles.fileLabel}>
                <input
                  type="file"
                  accept="audio/*,.mp3,.wav,.m4a,.flac,.ogg,.opus"
                  style={{ display: "none" }}
                  onChange={pickFile}
                  disabled={running}
                />
                {file ? file.name : "Choose an audio file…"}
              </label>
              <div style={styles.hint}>
                Spotify DRM blocks raw audio access from the client, so pick the matching local
                file (your download, vinyl rip, etc.). The download mode avoids this entirely.
              </div>
            </>
          )}
        </div>

        {(mode === "align" || mode === "download") && (
          <div style={styles.section}>
            <label style={styles.label}>Lyrics (unsynced text, optional)</label>
            <textarea
              style={styles.textarea}
              value={lyrics}
              onChange={(e: any) => setLyrics(e.target.value)}
              rows={6}
              placeholder="Paste plain lyrics here, one line per phrase. Leave blank to transcribe from audio."
              disabled={running}
            />
            <div style={styles.hint}>One line per lyric phrase gives the best phrasing. Leave blank in download mode to have the backend transcribe.</div>
          </div>
        )}

        {mode === "refine" && (
          <div style={styles.section}>
            <label style={styles.label}>Sentence timings (auto-detected)</label>
            <textarea
              style={styles.textarea}
              value={sentences}
              rows={4}
              readOnly
            />
            <div style={styles.hint}>
              These line timings from Spicy Lyrics will be refined to word-level.
            </div>
          </div>
        )}

        {state.kind === "running" && (
          <div style={styles.statusRow}>
            <div style={styles.spinner} />
            <div>{state.stage}</div>
            <button style={styles.cancelBtn} onClick={cancel}>Cancel</button>
          </div>
        )}
        {state.kind === "error" && (
          <div style={styles.errorBox}>{state.message}</div>
        )}
        {state.kind === "done" && (
          <div style={styles.doneBox}>
            <div>Lyrics updated. {state.result.notes.length ? state.result.notes.join(" ") : ""}</div>
            {state.result.degraded.length > 0 && (
              <div style={styles.warn}>
                Degraded stages: {state.result.degraded.join(", ")}. Timings may be approximate.
              </div>
            )}
            {(state.result.confidence || state.result.provenance) && (
              <div style={styles.hint}>{describeResultEvidence(state.result)}</div>
            )}
            {props.settings.captureCorrections && (
              <div style={styles.correctionBox}>
                <label style={styles.label}>Report a presentation issue (optional)</label>
                <input
                  style={styles.numberInput}
                  type="number"
                  min={0}
                  placeholder="Source line index"
                  value={correctionLine}
                  onChange={(e: any) => setCorrectionLine(e.target.value)}
                />
                <textarea
                  style={styles.textarea}
                  rows={2}
                  placeholder="Example: line starts about 120 ms late"
                  value={correctionNote}
                  onChange={(e: any) => setCorrectionNote(e.target.value)}
                />
                <button
                  style={styles.btn}
                  onClick={reportCorrection}
                  disabled={correctionState === "sending" || !correctionNote.trim()}
                >
                  {correctionState === "sending" ? "Saving…" : correctionState === "sent" ? "Correction saved" : "Save correction"}
                </button>
                <div style={styles.hint}>Only this explicit note and timing evidence are sent. Audio is never captured.</div>
              </div>
            )}
          </div>
        )}

        <div style={styles.actions}>
          <button style={styles.btn} onClick={props.onOpenSettings} disabled={running}>Settings</button>
          <button style={styles.btn} onClick={props.onClose} disabled={running}>Close</button>
          <button
            style={{ ...styles.btn, ...styles.primaryBtn, opacity: running || (mode !== "download" && !file) ? 0.6 : 1 }}
            onClick={run}
            disabled={running || (mode !== "download" && !file)}
          >
            {running ? "Working…" : "Sync & inject"}
          </button>
        </div>

        <div style={{ ...styles.hint, marginTop: 8 }}>{describeMode(mode)}</div>
      </div>
    </div>
  );
}

function ModeRow(props: {
  mode: Mode;
  setMode: (m: Mode) => void;
  disabled: boolean;
  styles: ReturnType<typeof panelStyles>;
}) {
  const items: { id: Mode; label: string }[] = [
    { id: "download", label: "YouTube Music" },
    { id: "transcribe", label: "Transcribe" },
    { id: "align", label: "Align lyrics" },
    { id: "refine", label: "Refine line sync" },
  ];
  return (
    <div style={props.styles.modeRow}>
      {items.map((it) => (
        <button
          key={it.id}
          style={{
            ...props.styles.modeBtn,
            ...(props.mode === it.id ? props.styles.modeBtnActive : {}),
          }}
          onClick={() => props.setMode(it.id)}
          disabled={props.disabled}
        >
          {it.label}
        </button>
      ))}
    </div>
  );
}

function panelStyles() {
  const card = {
    background: "var(--spice-card)",
    color: "var(--spice-text)",
    borderRadius: 12,
    width: 460,
    maxWidth: "92vw",
    maxHeight: "90vh",
    overflow: "auto",
    padding: 20,
    boxShadow: "0 12px 48px rgba(0,0,0,0.4)",
    fontFamily: "var(--spice-font)",
    border: "1px solid rgba(255,255,255,0.08)",
  } as React.CSSProperties;
  return {
    overlay: {
      position: "fixed",
      inset: 0,
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      background: "rgba(0,0,0,0.55)",
      zIndex: 100000,
    } as React.CSSProperties,
    card,
    header: {
      display: "flex",
      alignItems: "center",
      gap: 10,
      marginBottom: 14,
    } as React.CSSProperties,
    title: { fontSize: 18, fontWeight: 700 } as React.CSSProperties,
    subtitle: { fontSize: 13, opacity: 0.7, flex: 1 } as React.CSSProperties,
    closeBtn: {
      border: "none",
      background: "transparent",
      color: "inherit",
      fontSize: 22,
      cursor: "pointer",
      lineHeight: 1,
    } as React.CSSProperties,
    modeRow: { display: "flex", gap: 6, marginBottom: 14 } as React.CSSProperties,
    modeBtn: {
      flex: 1,
      padding: "7px 8px",
      borderRadius: 8,
      border: "1px solid rgba(255,255,255,0.1)",
      background: "transparent",
      color: "var(--spice-text)",
      cursor: "pointer",
      fontSize: 12,
    } as React.CSSProperties,
    modeBtnActive: {
      background: "var(--spice-button)",
      color: "var(--spice-text)",
      borderColor: "transparent",
      fontWeight: 600,
    } as React.CSSProperties,
    section: { marginTop: 12 } as React.CSSProperties,
    label: { display: "block", fontSize: 12, opacity: 0.85, marginBottom: 4 } as React.CSSProperties,
    fileLabel: {
      display: "block",
      border: "1px dashed rgba(255,255,255,0.25)",
      borderRadius: 8,
      padding: "12px 10px",
      cursor: "pointer",
      fontSize: 13,
      textAlign: "center",
    } as React.CSSProperties,
    textarea: {
      width: "100%",
      boxSizing: "border-box",
      background: "rgba(0,0,0,0.2)",
      color: "var(--spice-text)",
      border: "1px solid rgba(255,255,255,0.12)",
      borderRadius: 8,
      padding: 8,
      fontFamily: "inherit",
      fontSize: 12,
    } as React.CSSProperties,
    numberInput: {
      width: 120,
      boxSizing: "border-box",
      background: "rgba(0,0,0,0.2)",
      color: "var(--spice-text)",
      border: "1px solid rgba(255,255,255,0.12)",
      borderRadius: 8,
      padding: 8,
      fontFamily: "inherit",
      fontSize: 12,
    } as React.CSSProperties,
    hint: { fontSize: 11, opacity: 0.6, marginTop: 4 } as React.CSSProperties,
    statusRow: {
      display: "flex",
      alignItems: "center",
      gap: 10,
      marginTop: 14,
      fontSize: 12,
      opacity: 0.9,
    } as React.CSSProperties,
    spinner: {
      width: 14,
      height: 14,
      borderRadius: "50%",
      border: "2px solid rgba(255,255,255,0.25)",
      borderTopColor: "var(--spice-button)",
      animation: "ttml-sync-spin 0.8s linear infinite",
    } as React.CSSProperties,
    cancelBtn: {
      marginLeft: "auto",
      border: "1px solid rgba(255,255,255,0.2)",
      background: "transparent",
      color: "inherit",
      borderRadius: 6,
      padding: "2px 8px",
      cursor: "pointer",
      fontSize: 11,
    } as React.CSSProperties,
    errorBox: {
      marginTop: 12,
      padding: 8,
      borderRadius: 8,
      background: "rgba(220,60,60,0.15)",
      border: "1px solid rgba(220,60,60,0.4)",
      fontSize: 12,
    } as React.CSSProperties,
    doneBox: {
      marginTop: 12,
      padding: 8,
      borderRadius: 8,
      background: "rgba(60,200,120,0.12)",
      border: "1px solid rgba(60,200,120,0.35)",
      fontSize: 12,
    } as React.CSSProperties,
    warn: { marginTop: 6, opacity: 0.8 } as React.CSSProperties,
    correctionBox: {
      marginTop: 10,
      paddingTop: 8,
      borderTop: "1px solid rgba(255,255,255,0.12)",
    } as React.CSSProperties,
    actions: {
      display: "flex",
      gap: 8,
      justifyContent: "flex-end",
      marginTop: 16,
    } as React.CSSProperties,
    btn: {
      padding: "8px 14px",
      borderRadius: 8,
      border: "1px solid rgba(255,255,255,0.15)",
      background: "transparent",
      color: "var(--spice-text)",
      cursor: "pointer",
    } as React.CSSProperties,
    primaryBtn: {
      background: "var(--spice-button)",
      color: "var(--spice-text)",
      border: "none",
      fontWeight: 600,
    } as React.CSSProperties,
  };
}

function describeResultEvidence(result: ProcessResult): string {
  const parts: string[] = [];
  const level = result.confidence?.confidenceLevel;
  if (level) parts.push(`confidence ${level}`);
  if (typeof result.confidence?.confidence === "number") {
    parts.push(`confidence ${(result.confidence.confidence * 100).toFixed(0)}%`);
  }
  if (typeof result.confidence?.uncertaintyMs === "number") {
    parts.push(`±${Math.round(result.confidence.uncertaintyMs)} ms`);
  }
  if (typeof result.confidence?.uncertainWords === "number" && result.confidence.uncertainWords > 0) {
    parts.push(`${result.confidence.uncertainWords} words uncertain`);
  }
  if (result.provenance?.sourceLinesPreserved) {
    parts.push(`${result.provenance.sourceLineCount ?? 0} source lines preserved`);
  }
  if (result.provenance?.sourceLinesActionable === false) {
    parts.push("source-line mapping unavailable");
  }
  return parts.length ? `Evidence: ${parts.join(", ")}.` : "Evidence sidecar received.";
}
