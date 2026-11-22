// Inject generated TTML into Spicy Lyrics' local lyrics database so its
// fetchLyrics pipeline picks our word-level sync up on the next lyrics load.
//
// Spicy Lyrics opens an IndexedDB named "spicylyrics" with an object store
// "lyricsStore" (see spicy-lyrics/src/utils/db.ts). The store is keyed by
// track URI and holds a raw TTML string. On a track change, Spicy Lyrics'
// LocalLyricsManager.get(uri) reads this BEFORE the remote provider API and
// parses the TTML via its ParseTTML helper, then renders it as Syllable
// lyrics.
//
// We use the raw IndexedDB API so there is no build-time dependency on the
// `idb` package and no import from Spicy Lyrics' modules.

import { applyPlaybackOffset, emitPresentationEvaluation } from "./presentation";

const DB_NAME = "spicylyrics";
const STORE_NAME = "lyricsStore";
const META_DB_NAME = "ttml-sync-cache";
const META_STORE_NAME = "ttmlMeta";
const META_SCHEMA = 3;

interface TtmlCacheMeta {
  schema: number;
  uri: string;
  cacheKey: string;
  updatedAt: number;
}

function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    // Never request a fixed version.  Spicy Lyrics opens "spicylyrics" at
    // whatever version already exists and may raise it (upstream and forks
    // both do).  ``indexedDB.open(DB_NAME, 1)`` throws ``VersionError`` as soon
    // as the stored version is higher, which would silently break every
    // injection, so open unversioned and mirror upstream's own fallback:
    // create the store only when it is missing.
    const req = indexedDB.open(DB_NAME);
    req.onerror = () => reject(req.error);
    req.onsuccess = () => {
      const db = req.result;
      if (db.objectStoreNames.contains(STORE_NAME)) {
        resolve(db);
        return;
      }
      // Spicy Lyrics has not created its store yet (fresh profile) or this is
      // a database we just created.  Add the store at the next version so the
      // primary key layout matches what Spicy Lyrics writes.
      const nextVersion = db.version + 1;
      db.close();
      const upgraded = indexedDB.open(DB_NAME, nextVersion);
      upgraded.onupgradeneeded = () => {
        const created = upgraded.result;
        if (!created.objectStoreNames.contains(STORE_NAME)) {
          created.createObjectStore(STORE_NAME);
        }
      };
      upgraded.onerror = () => reject(upgraded.error);
      upgraded.onsuccess = () => resolve(upgraded.result);
    };
  });
}

function openMetaDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(META_DB_NAME, 1);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(META_STORE_NAME)) {
        db.createObjectStore(META_STORE_NAME);
      }
    };
  });
}

async function writeCacheMeta(meta: TtmlCacheMeta): Promise<void> {
  const db = await openMetaDB();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(META_STORE_NAME, "readwrite");
    tx.objectStore(META_STORE_NAME).put(meta, meta.uri);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

async function readCacheMeta(uri: string): Promise<TtmlCacheMeta | null> {
  const db = await openMetaDB();
  const value = await new Promise<TtmlCacheMeta | null>((resolve, reject) => {
    const tx = db.transaction(META_STORE_NAME, "readonly");
    const req = tx.objectStore(META_STORE_NAME).get(uri);
    req.onsuccess = () => resolve((req.result as TtmlCacheMeta) ?? null);
    req.onerror = () => reject(req.error);
  });
  db.close();
  return value;
}

async function removeCacheMeta(uri: string): Promise<void> {
  try {
    const db = await openMetaDB();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(META_STORE_NAME, "readwrite");
      tx.objectStore(META_STORE_NAME).delete(uri);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    // best-effort cleanup
  }
}

async function putRawTtml(uri: string, renderedTtml: string): Promise<void> {
  const db = await openDB();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    tx.objectStore(STORE_NAME).put(renderedTtml, uri);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

async function removeRawTtml(uri: string): Promise<void> {
  try {
    const db = await openDB();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(uri);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    // best-effort cleanup
  }
}

/**
 * Persist generated TTML with the exact recording/version identity that
 * produced it. The raw value remains keyed by Spotify URI because Spicy Lyrics
 * reads that shape, while the separate manifest prevents a different version
 * from treating the raw value as its own.
 */
export async function putLocalTtml(
  uri: string,
  ttml: string,
  cacheKey: string,
  offsetMs = 0,
): Promise<void> {
  const renderedTtml = applyPlaybackOffset(ttml, offsetMs);
  await putRawTtml(uri, renderedTtml);
  try {
    await writeCacheMeta({
      schema: META_SCHEMA,
      uri,
      cacheKey,
      updatedAt: Date.now(),
    });
  } catch {
    // An unmarked raw value is deliberately ignored on the next lookup. Cache
    // metadata failure must never turn a successful alignment into a failure.
  }
  emitPresentationEvaluation({ event: "rendered", trackUri: uri, offsetMs });
}

export async function getLocalTtml(uri: string, cacheKey: string): Promise<string | null> {
  try {
    const meta = await readCacheMeta(uri);
    if (!meta || meta.schema !== META_SCHEMA || meta.cacheKey !== cacheKey) {
      // Do not leave a URI-only or other-version raw value for detect.ts to
      // mistake for a valid word-level result during the same song change.
      await removeRawTtml(uri);
      return null;
    }
    const db = await openDB();
    const value = await new Promise<string | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(uri);
      req.onsuccess = () => resolve((req.result as string) ?? null);
      req.onerror = () => reject(req.error);
    });
    db.close();
    return value;
  } catch {
    await removeRawTtml(uri);
    return null;
  }
}

export async function removeLocalTtml(uri: string): Promise<void> {
  await removeRawTtml(uri);
  await removeCacheMeta(uri);
}

/**
 * Tell Spicy Lyrics to refresh its lyrics for the current track, so it picks
 * up the TTML we just wrote. Spicy Lyrics listens to `songchange` and rereads
 * LocalLyricsManager; the cleanest non-invasive way to re-fire that flow is
 * to dispatch a songchange event through Spicetify's player.
 *
 * Spicy Lyrics 6.4.70 also keeps its currently applied payload in a private
 * in-memory atom and checks that before LocalLyricsManager. There is no public
 * state-reset API, so a same-track refresh can still be short-circuited when
 * that atom already contains this URI. The persisted TTML remains authoritative
 * on the next fresh lyrics load (for example, after changing tracks).
 */
export function refreshSpicyLyrics(trackUri?: string): void {
  const uri = trackUri ?? Spicetify?.Player?.data?.item?.uri;

  // Older Spicy Lyrics builds persist the currently loaded payload under this
  // key and inspect it before LocalLyricsManager. Clear it before dispatching,
  // not after: dispatchEvent invokes the songchange listeners synchronously,
  // so clearing afterwards is too late for the refresh fetch.
  try {
    localStorage.removeItem("SpicyLyrics_LyricsData");
  } catch {
    // ignore
  }

  try {
    // Spicy Lyrics 6.4.70 forwards this event and only calls fetchLyrics when
    // event.data.item.uri exists. Older builds tolerate the same payload.
    const player = Spicetify?.Player;
    if (player && typeof player.dispatchEvent === "function") {
      const event = new Event("songchange") as Event & {
        data?: { item?: { uri?: string } };
      };
      if (uri) {
        Object.defineProperty(event, "data", {
          configurable: true,
          enumerable: true,
          value: { item: { uri } },
        });
      }
      player.dispatchEvent(event);
    }
  } catch {
    // best-effort; the user can skip and come back to force a re-fetch.
  }
}
