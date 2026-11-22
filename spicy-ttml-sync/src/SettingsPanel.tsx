import { Settings, setSetting } from "./settings";

interface SettingsPanelProps {
  settings: Settings;
  onClose: () => void;
}

/**
 * Standalone settings page. Spicy Lyrics renders settings as a fresh React
 * page inside its modal instead of mixing settings navigation into a task
 * form. Keep the same separation here so settings can be opened without a
 * current track or an in-flight sync job.
 */
export function SettingsPanel({ settings, onClose }: SettingsPanelProps) {
  const { useState } = React;
  const [backendUrl, setBackendUrl] = useState(settings.backendUrl);
  const [apiToken, setApiToken] = useState(settings.apiToken);
  const [autoSync, setAutoSync] = useState(settings.autoSync);
  const [autoPrompt, setAutoPrompt] = useState(settings.autoPrompt && !settings.hideInlinePrompt);
  const [persistence, setPersistence] = useState(settings.persistence);
  const [clientOffsetMs, setClientOffsetMs] = useState(settings.clientPlaybackOffsetMs);
  const [captureCorrections, setCaptureCorrections] = useState(settings.captureCorrections);

  const save = <K extends keyof Settings>(key: K, value: Settings[K]) => {
    setSetting(key, value);
  };

  return (
    <div style={styles.overlay} onClick={onClose}>
      <div style={styles.card} onClick={(event: any) => event.stopPropagation()}>
        <div style={styles.header}>
          <div>
            <div style={styles.title}>TTML Sync settings</div>
            <div style={styles.subtitle}>Saved locally and applied to future syncs.</div>
          </div>
          <button style={styles.closeButton} onClick={onClose} title="Close">×</button>
        </div>

        <SettingsSection title="Backend">
          <SettingRow label="Backend URL" description="The headless TTML Fixer server used for processing.">
            <input
              type="url"
              value={backendUrl}
              onChange={(event: any) => {
                const value = event.target.value;
                setBackendUrl(value);
                save("backendUrl", value);
              }}
              style={styles.textInput}
              placeholder="http://127.0.0.1:8000"
            />
          </SettingRow>
          <SettingRow
            label="API token"
            description="Optional bearer token for a backend running in public-instance mode. Leave empty for a local backend."
          >
            <input
              type="password"
              value={apiToken}
              onChange={(event: any) => {
                const value = event.target.value;
                setApiToken(value);
                save("apiToken", value);
              }}
              style={styles.textInput}
              placeholder="(none)"
              autoComplete="off"
              spellCheck={false}
            />
          </SettingRow>
        </SettingsSection>

        <SettingsSection title="Automation">
          <SettingRow label="Automatically sync lyrics" description="Process tracks when lyrics are missing, unsynced, or only line-synced.">
            <Toggle
              checked={autoSync}
              onChange={(checked) => {
                setAutoSync(checked);
                save("autoSync", checked);
              }}
            />
          </SettingRow>
          <SettingRow label="Show inline retry prompt" description="Show a now-playing-bar prompt when automatic sync is disabled or fails.">
            <Toggle
              checked={autoPrompt}
              onChange={(checked) => {
                setAutoPrompt(checked);
                save("autoPrompt", checked);
                save("hideInlinePrompt", !checked);
              }}
            />
          </SettingRow>
        </SettingsSection>

        <SettingsSection title="Storage and playback">
          <SettingRow label="Persist generated TTML" description="Store completed lyrics in Spicy Lyrics' local database across restarts.">
            <Toggle
              checked={persistence === "persistent"}
              onChange={(checked) => {
                const value = checked ? "persistent" : "temporary";
                setPersistence(value);
                save("persistence", value);
              }}
            />
          </SettingRow>
          <SettingRow label="Client playback offset" description="Presentation-only compensation in milliseconds. TTML timestamps remain canonical.">
            <input
              type="number"
              value={clientOffsetMs}
              onChange={(event: any) => {
                const value = Number(event.target.value) || 0;
                setClientOffsetMs(value);
                save("clientPlaybackOffsetMs", value);
              }}
              style={styles.numberInput}
            />
          </SettingRow>
        </SettingsSection>

        <SettingsSection title="Feedback">
          <SettingRow label="Allow explicit correction capture" description="Only explicitly submitted timing notes are sent. Audio is never captured.">
            <Toggle
              checked={captureCorrections}
              onChange={(checked) => {
                setCaptureCorrections(checked);
                save("captureCorrections", checked);
              }}
            />
          </SettingRow>
        </SettingsSection>

        <div style={styles.footer}>
          <span style={styles.hint}>Changes are saved immediately under TTMLSync.*.</span>
          <button style={styles.primaryButton} onClick={onClose}>Done</button>
        </div>
      </div>
    </div>
  );
}

function SettingsSection(props: { title: string; children?: any }) {
  return (
    <section style={styles.section}>
      <h2 style={styles.sectionTitle}>{props.title}</h2>
      {props.children}
    </section>
  );
}

function SettingRow(props: { label: string; description: string; children?: any }) {
  return (
    <div style={styles.row}>
      <div style={styles.labelWrap}>
        <div style={styles.label}>{props.label}</div>
        <div style={styles.description}>{props.description}</div>
      </div>
      <div style={styles.control}>{props.children}</div>
    </div>
  );
}

function Toggle(props: { checked: boolean; onChange: (checked: boolean) => void }) {
  return (
    <label style={styles.toggle}>
      <input
        type="checkbox"
        checked={props.checked}
        style={{ display: "none" }}
        onChange={(event: any) => props.onChange(event.target.checked)}
      />
      <span style={{
        ...styles.toggleTrack,
        background: props.checked ? "var(--spice-button)" : "rgba(255,255,255,0.18)",
      }}>
        <span style={{
          ...styles.toggleThumb,
          transform: props.checked ? "translateX(18px)" : "translateX(0)",
        }} />
      </span>
    </label>
  );
}

const styles = {
  overlay: {
    position: "fixed",
    inset: 0,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    background: "rgba(0,0,0,0.55)",
    zIndex: 100000,
  } as React.CSSProperties,
  card: {
    width: 560,
    maxWidth: "92vw",
    maxHeight: "86vh",
    overflow: "auto",
    padding: 22,
    borderRadius: 14,
    background: "var(--spice-card)",
    color: "var(--spice-text)",
    boxShadow: "0 18px 60px rgba(0,0,0,0.5)",
    border: "1px solid rgba(255,255,255,0.1)",
    fontFamily: "var(--spice-font, sans-serif)",
  } as React.CSSProperties,
  header: {
    display: "flex",
    alignItems: "flex-start",
    justifyContent: "space-between",
    gap: 16,
    marginBottom: 12,
  } as React.CSSProperties,
  title: { fontSize: 20, fontWeight: 700 } as React.CSSProperties,
  subtitle: { marginTop: 4, fontSize: 12, opacity: 0.65 } as React.CSSProperties,
  closeButton: {
    border: "none",
    background: "transparent",
    color: "inherit",
    fontSize: 24,
    lineHeight: 1,
    cursor: "pointer",
  } as React.CSSProperties,
  section: {
    paddingTop: 14,
    marginTop: 14,
    borderTop: "1px solid rgba(255,255,255,0.1)",
  } as React.CSSProperties,
  sectionTitle: {
    margin: "0 0 6px",
    fontSize: 14,
    fontWeight: 700,
  } as React.CSSProperties,
  row: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 18,
    padding: "10px 8px",
    borderRadius: 8,
  } as React.CSSProperties,
  labelWrap: { flex: 1, minWidth: 0 } as React.CSSProperties,
  label: { fontSize: 13, fontWeight: 600 } as React.CSSProperties,
  description: { marginTop: 3, fontSize: 11, lineHeight: 1.4, opacity: 0.62 } as React.CSSProperties,
  control: { flexShrink: 0 } as React.CSSProperties,
  textInput: {
    width: 230,
    boxSizing: "border-box",
    padding: "8px 9px",
    borderRadius: 7,
    border: "1px solid rgba(255,255,255,0.15)",
    background: "rgba(0,0,0,0.22)",
    color: "var(--spice-text)",
    font: "inherit",
    fontSize: 12,
  } as React.CSSProperties,
  numberInput: {
    width: 110,
    boxSizing: "border-box",
    padding: "8px 9px",
    borderRadius: 7,
    border: "1px solid rgba(255,255,255,0.15)",
    background: "rgba(0,0,0,0.22)",
    color: "var(--spice-text)",
    font: "inherit",
    fontSize: 12,
  } as React.CSSProperties,
  toggle: { display: "inline-flex", cursor: "pointer" } as React.CSSProperties,
  toggleTrack: {
    display: "inline-flex",
    alignItems: "center",
    width: 42,
    height: 24,
    padding: 2,
    boxSizing: "border-box",
    borderRadius: 14,
    transition: "background 0.2s ease",
  } as React.CSSProperties,
  toggleThumb: {
    display: "block",
    width: 20,
    height: 20,
    borderRadius: "50%",
    background: "#fff",
    boxShadow: "0 2px 5px rgba(0,0,0,0.4)",
    transition: "transform 0.2s ease",
  } as React.CSSProperties,
  footer: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
    marginTop: 18,
  } as React.CSSProperties,
  hint: { fontSize: 11, opacity: 0.6 } as React.CSSProperties,
  primaryButton: {
    border: "none",
    borderRadius: 8,
    padding: "8px 16px",
    background: "var(--spice-button)",
    color: "var(--spice-text)",
    cursor: "pointer",
    fontWeight: 600,
  } as React.CSSProperties,
};
