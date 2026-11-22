// Runtime smoke test for Spicetify's legacy ReactDOM environment. The real
// client has shipped builds where ReactDOM is available through Spicetify and
// only exposes render/unmountComponentAtNode, not createRoot.

const menuItems = [];
const appended = [];
let renderedPanel = null;
let unmounted = false;

function element(tag) {
  return {
    tag,
    id: "",
    className: "",
    textContent: "",
    title: "",
    style: {},
    children: [],
    appendChild(child) { this.children.push(child); },
    addEventListener() {},
    remove() {
      const index = appended.indexOf(this);
      if (index >= 0) appended.splice(index, 1);
    },
  };
}

const stored = new Map([
  ["TTMLSync.autoSync", "false"],
]);

globalThis.window = globalThis;
globalThis.localStorage = {
  get length() { return stored.size; },
  getItem(key) { return stored.has(key) ? stored.get(key) : null; },
  setItem(key, value) { stored.set(key, String(value)); },
  key(index) { return [...stored.keys()][index] ?? null; },
};
globalThis.document = {
  body: {
    appendChild(node) { appended.push(node); },
  },
  head: { appendChild() {} },
  createElement: element,
  getElementById() { return null; },
  querySelector() { return null; },
};
globalThis.React = {
  createElement(type, props, ...children) { return { type, props: props ?? {}, children }; },
};
// Avoid auto-sync retry timers keeping the smoke test alive.
globalThis.setTimeout = () => 0;
globalThis.clearTimeout = () => {};

globalThis.Spicetify = {
  Player: {
    data: {
      item: {
        uri: "spotify:track:test",
        name: "Metadata Song",
        artists: [{ name: "Metadata Artist" }],
        album: { name: "Metadata Album", artists: [{ name: "Metadata Artist" }] },
        duration: { milliseconds: 180000 },
      },
    },
    addEventListener() {},
  },
  Menu: {
    Item: class {
      constructor(label, _checked, callback) {
        this.label = label;
        this.callback = callback;
        menuItems.push(this);
      }
      register() {}
    },
  },
  ReactDOM: {
    render(node) { renderedPanel = node; },
    unmountComponentAtNode() { unmounted = true; },
  },
  showNotification(message, isError) {
    if (isError) throw new Error(`Unexpected Spicetify error notification: ${message}`);
  },
};

await import(`./ttml-sync.mjs?runtime-smoke=${Date.now()}`);

const opener = menuItems.find((item) => item.label === "TTML Sync: open panel");
if (!opener) throw new Error("TTML Sync menu opener was not registered");
opener.callback();

if (!renderedPanel) throw new Error("Panel was not rendered through legacy ReactDOM.render");
if (renderedPanel.type?.name !== "SyncPanel") {
  throw new Error(`Expected SyncPanel, got ${renderedPanel.type?.name ?? "unknown"}`);
}
if (appended.length !== 1 || appended[0].id !== "ttml-sync-root") {
  throw new Error("Panel root was not attached to document.body");
}

renderedPanel.props.onClose();
if (!unmounted) throw new Error("Legacy ReactDOM panel was not unmounted");
if (appended.length !== 0) throw new Error("Panel root was not removed on close");

const settingsOpener = menuItems.find((item) => item.label === "TTML Sync: settings");
if (!settingsOpener) throw new Error("TTML Sync settings menu opener was not registered");
settingsOpener.callback();
if (!renderedPanel || renderedPanel.type?.name !== "SettingsPanel") {
  throw new Error("Settings panel was not rendered through the React root");
}
renderedPanel.props.onClose();
if (!unmounted) throw new Error("Settings panel was not unmounted");
if (appended.length !== 0) throw new Error("Settings panel root was not removed on close");

console.log("RUNTIME PANEL CHECK PASS");
