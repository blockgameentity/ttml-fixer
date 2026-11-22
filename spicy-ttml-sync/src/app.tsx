// TTML Sync entry point. Registers a Spicetify menu item, a topbar button
// that opens the sync panel, and (optionally) an inline "Sync lyrics" pill in
// the now-playing bar whenever Spicy Lyrics reports missing or only
// line/static-synced lyrics.
//
// Audio acquisition is a manual step: Spotify's DRM prevents extensions from
// reading track audio, so the user supplies a matching local file. This is the
// only practical path; the backend (see ../backend) does the alignment and
// returns word-level TTML that we inject into Spicy Lyrics' IndexedDB.

import stylesCss from "./styles.css";
import { getSettings, Settings } from "./settings";
import { getCurrentLyrics, getCurrentLyricsAsync, lyricSourceLines, lyricsToPlainText, lineToSentences, SyncLevel } from "./detect";
import { SyncPanel } from "./SyncPanel";
import { SettingsPanel } from "./SettingsPanel";
import { autoSyncOnSongChange, autoSyncStatus, retrySync } from "./auto-sync";
import { TrackContext } from "./backend";
import { versionTagsForTrack } from "./cache-identity";

let panelRoot: any = null;
let panelContainer: HTMLDivElement | null = null;
let inlinePill: HTMLButtonElement | null = null;

function currentTrackUri(): string | undefined {
  return Spicetify.Player?.data?.item?.uri;
}

function currentTrackDurationMs(): number | null {
  const d = Spicetify.Player?.data?.item?.duration;
  if (typeof d === "object" && d) {
    // Spotify's duration can be either a plain number (ms) or
    // {milliseconds: number, ...}. Accept both.
    if (typeof d.milliseconds === "number") return d.milliseconds;
  }
  if (typeof d === "number") return d;
  return null;
}

function currentTrackContext(level: SyncLevel, lyricData?: any): TrackContext {
  const item: any = Spicetify.Player?.data?.item ?? {};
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

function recommendedMode(level: SyncLevel): "download" | "transcribe" | "align" | "refine" {
  // "download" is the preferred default for every level when a real Spotify
  // track is playing: no local audio file needed.
  if (level === "none") return "download";   // no lyrics: transcribe via download
  if (level === "static") return "download"; // unsynced text: align via download
  if (level === "line") return "refine";      // line sync: refine to word
  return "refine";                            // already syllable: still allow refine
}

export async function main() {
  // Wait until Spicetify's internal Player API is ready.
  if (!Spicetify?.Player?.data) {
    setTimeout(main, 1000);
    return;
  }

  injectSpinnerKeyframes();

  // Menu item to open the panel manually.
  new Spicetify.Menu.Item(
    "TTML Sync: open panel",
    false,
    () => openPanelFromCurrent(),
    // SVG magic-wand icon.
    `<svg viewBox="0 0 16 16" height="16" width="16" fill="currentcolor"><path d="M11.5 2.5a1 1 0 0 1 2 0v2h2a1 1 0 1 1 0 2h-2v2a1 1 0 1 1-2 0v-2h-2a1 1 0 1 1 0-2h2v-2zM4.2 11.8l-1.4 1.4a1 1 0 1 1-1.4-1.4l1.4-1.4 1.4 1.4zm-1.8-3.2a1 1 0 1 1 0-2.4 1 1 0 0 1 2.4z"/></svg>`,
  ).register();

  // Topbar button (placed alongside Spicy Lyrics' buttons when possible).
  addButton();
  registerSettingsMenuItem();

  // Watch for song changes to re-evaluate the inline prompt.
  Spicetify.Player.addEventListener("songchange", onSongChange);
  onSongChange();
}

function onSongChange() {
  // The fully automatic flow: spy on Spicy Lyrics' state and, if needed,
  // download + align + inject without any user interaction. This is what the
  // user asked for ("automatically detects if: lyrics are not present, then
  // transcribe. if lyrics are there but not time-synced, then do that. if
  // lyrics are line-level time synced, but not word-level synced, then do
  // that"). The inline pill is a fallback for when this is disabled or fails.
  autoSyncOnSongChange();

  // Re-evaluate the inline prompt shortly after the song loads, giving Spicy
  // Lyrics time to fetch its lyrics first.
  setTimeout(updateInlinePrompt, 1500);
  setTimeout(updateInlinePrompt, 4000);
  setTimeout(updateInlinePrompt, 8000);
}

async function updateInlinePrompt() {
  removeInlinePrompt();
  const settings = getSettings();
  // If auto-sync is on and capable, only show the pill as a failure fallback
  // (autoSyncStatus returns "failed"), never as a fresh prompt.
  const uri = currentTrackUri();
  if (!uri) return;
  if (uri.startsWith("spotify:local:") || uri.startsWith("spotify:episode:")) return;

  const cur = await getCurrentLyricsAsync(uri);
  if (cur.level === "syllable") return; // already word-level

  if (settings.autoSync) {
    // Auto-sync is already driving the pipeline in the background. The pill
    // appears only after auto-sync has given up (or hasn't reached this make
    // yet). Clicking it retries the manual panel.
    if (autoSyncStatus(uri) !== "failed" || !settings.autoPrompt || settings.hideInlinePrompt) return;
    showPill(
      uri,
      `Auto-sync failed — retry manually`,
      `Open the TTML Sync panel to retry`
    );
    return;
  }

  // Auto-sync disabled: show the detection-only pill as before.
  if (!settings.autoPrompt || settings.hideInlinePrompt) return;
  const label = cur.level === "none" ? "No lyrics — sync with TTML Sync"
    : cur.level === "static" ? "Lyrics unsynced — sync with TTML Sync"
    : "Lyrics are line-only — upgrade to word sync";
  showPill(uri, label, "Open the TTML Sync panel to upgrade these lyrics");
}

function showPill(_uri: string, label: string, title: string) {
  inlinePill = document.createElement("button");
  inlinePill.className = "ttml-sync-pill";
  inlinePill.textContent = label;
  inlinePill.title = title;
  inlinePill.addEventListener("click", () => {
    retrySync(_uri);
    openPanelFromCurrent();
  });
  const container = document.querySelector<HTMLElement>(
    ".main-nowPlayingBar-extraControls"
  ) || document.querySelector<HTMLElement>(".Root__top-container");
  if (container) {
    inlinePill.style.order = "99999";
    container.appendChild(inlinePill);
  } else {
    inlinePill = null;
  }
}

function removeInlinePrompt() {
  if (inlinePill) {
    inlinePill.remove();
    inlinePill = null;
  }
}

function addButton() {
  try {
    if (Spicetify?.Topbar?.registerButton) {
      Spicetify.Topbar.registerButton(
        "TTML Sync",
        // magic-wand
        `<svg viewBox="0 0 16 16" height="14" width="14" fill="currentcolor"><path d="M11.5 2.5a1 1 0 0 1 2 0v2h2a1 1 0 1 1 0 2h-2v2a1 1 0 1 1-2 0v-2h-2a1 1 0 1 1 0-2h2v-2zM4.2 11.8l-1.4 1.4a1 1 0 1 1-1.4-1.4l1.4-1.4 1.4 1.4z"/></svg>`,
        () => openPanelFromCurrent(),
      );
      return;
    }
  } catch {
    // fall through
  }
  // Fallback: add an item to the profile menu.
  try {
    new Spicetify.Menu.Item("TTML Sync", false, () => openPanelFromCurrent()).register();
  } catch {
    // older spicetify without Menu.Item: console hint
    console.warn("[ttml-sync] no Topbar or Menu API; open via Spicetify.Keyboard bindings");
  }
}

function registerSettingsMenuItem() {
  try {
    new Spicetify.Menu.Item("TTML Sync: settings", false, () => openSettingsPanel()).register();
  } catch {
    // The sync panel still exposes a Settings button when Menu.Item is absent.
  }
}

function openPanelFromCurrent() {
  const settings = getSettings();
  const uri = currentTrackUri();
  const cur = uri ? getCurrentLyrics(uri) : { level: "none" as SyncLevel, data: null };
  const mode = recommendedMode(cur.level);
  const initialLyrics = (mode === "align" || mode === "download") ? (lyricsToPlainText(cur.data) ?? "") : "";
  const initialSentences = mode === "refine" ? (lineToSentences(cur.data) ?? "") : "";
  const searchQuery = "";
  const searchDurationMs = currentTrackDurationMs();
  openPanel(settings, mode, initialLyrics, initialSentences, searchQuery, searchDurationMs, currentTrackContext(cur.level, cur.data));
}

function openPanel(
  settings: Settings,
  mode: "download" | "transcribe" | "align" | "refine",
  initialLyrics: string,
  initialSentences: string,
  searchQuery: string,
  searchDurationMs: number | null,
  trackContext: TrackContext,
) {
  closePanel();
  const container = document.createElement("div");
  container.id = "ttml-sync-root";
  document.body.appendChild(container);
  panelContainer = container;
  const reactDom = resolveReactDom();
  if (!reactDom) {
    panelContainer.remove();
    panelContainer = null;
    console.error("[ttml-sync] ReactDOM is unavailable");
    Spicetify?.showNotification?.("TTML Sync: panel renderer unavailable", true);
    return;
  }
  const panel = React.createElement(SyncPanel, {
      settings,
      onClose: closePanel,
      onOpenSettings: openSettingsPanel,
      initialMode: mode,
      initialLyrics,
      initialSentences,
      searchQuery,
      searchDurationMs,
      trackContext,
    });
  mountReactPanel(reactDom, panel, container);
}

function openSettingsPanel() {
  closePanel();
  const container = document.createElement("div");
  container.id = "ttml-sync-settings-root";
  document.body.appendChild(container);
  panelContainer = container;
  const reactDom = resolveReactDom();
  if (!reactDom) {
    container.remove();
    panelContainer = null;
    console.error("[ttml-sync] ReactDOM is unavailable");
    Spicetify?.showNotification?.("TTML Sync: settings renderer unavailable", true);
    return;
  }
  mountReactPanel(reactDom, React.createElement(SettingsPanel, {
    settings: getSettings(),
    onClose: closePanel,
  }), container);
}

function mountReactPanel(reactDom: any, panel: any, container: HTMLElement) {
  if (typeof reactDom.createRoot === "function") {
    panelRoot = reactDom.createRoot(container);
    panelRoot.render(panel);
  } else if (typeof reactDom.render === "function") {
    reactDom.render(panel, container);
    panelRoot = {
      unmount: () => reactDom.unmountComponentAtNode?.(container),
    };
  } else {
    container.remove();
    if (panelContainer === container) panelContainer = null;
    console.error("[ttml-sync] ReactDOM has no supported render API");
    Spicetify?.showNotification?.("TTML Sync: unsupported panel renderer", true);
  }
}

function resolveReactDom(): any {
  return (globalThis as any).ReactDOM
    ?? Spicetify?.ReactDOM
    ?? Spicetify?.ReactComponent?.ReactDOM
    ?? null;
}

function closePanel() {
  if (panelRoot) {
    try { panelRoot.unmount(); } catch { /* ignore */ }
    panelRoot = null;
  }
  if (panelContainer) {
    panelContainer.remove();
    panelContainer = null;
  }
}

function injectSpinnerKeyframes() {
  if (document.getElementById("ttml-sync-keyframes")) return;
  const s = document.createElement("style");
  s.id = "ttml-sync-keyframes";
  s.textContent = `
    @keyframes ttml-sync-spin { to { transform: rotate(360deg); } }
    .ttml-sync-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 10px;
      border-radius: 999px;
      background: var(--spice-button);
      color: var(--spice-text);
      border: none;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      font-family: var(--spice-font, sans-serif);
    }
    .ttml-sync-pill::before {
      content: "";
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--spice-notification);
    }
    ${stylesCss}
  `;
  document.head.appendChild(s);
}

// Spicetify loads .mjs extensions as <script type="module"> — the browser
// executes the module's top-level code but does NOT invoke its default export.
// We must call main() here so the extension self-initializes.
main();

export default main;
