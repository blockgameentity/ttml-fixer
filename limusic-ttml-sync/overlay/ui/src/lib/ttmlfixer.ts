// TTML Fixer integration (injected by limusic-ttml-sync; not upstream code).
//
// Invoke wrappers for the `ttml_fixer_*` commands and the lyrics-ready watcher
// used by LyricsView. The overlay never touches upstream locale files; its
// English strings live in `TtmlFixerSettings.svelte`.
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import type { Lyrics } from './api';

/** One managed model's download state, as `/api/models/status` reports it. */
export interface TtmlFixerModelState {
	name: string;
	title: string;
	state: string;
	error?: string;
}

/** `ttml_fixer_status` result for the settings panel. */
export interface TtmlFixerStatus {
	/** The backend URL actually in use (setting or profile default). */
	backend: string;
	reachable: boolean;
	models: { models?: TtmlFixerModelState[]; error?: string };
	/** Video ids with a pipeline job in flight. */
	running: string[];
}

/** Backend reachability, model state, and in-flight jobs. */
export const ttmlFixerStatus = () => invoke<TtmlFixerStatus>('ttml_fixer_status');

/** Run the pipeline for a song now, regardless of auto-sync policy. */
export const ttmlFixerRunNow = (args: {
	videoId: string;
	title: string;
	artists: string;
	album?: string;
	duration?: number;
}) => invoke<void>('ttml_fixer_run_now', args);

/**
 * Watch for pipeline results landing in the lyrics cache (the Rust side emits
 * `ttml-fixer-lyrics-ready` with `{ videoId, lyrics }`). Returns a cleanup
 * function; safe to call from a Svelte `$effect` teardown.
 */
export function watchTtmlFixer(cb: (videoId: string, lyrics: Lyrics) => void): () => void {
	let stopped = false;
	let unlisten: (() => void) | undefined;
	listen<{ videoId: string; lyrics: Lyrics }>('ttml-fixer-lyrics-ready', (e) =>
		cb(e.payload.videoId, e.payload.lyrics)
	).then((u) => {
		if (stopped) u();
		else unlisten = u;
	});
	return () => {
		stopped = true;
		unlisten?.();
	};
}
