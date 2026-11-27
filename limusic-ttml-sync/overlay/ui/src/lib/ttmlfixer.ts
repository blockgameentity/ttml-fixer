// TTML Fixer integration (injected by limusic-ttml-sync; not upstream code).
//
// Invoke wrappers for the `ttml_fixer_*` commands. Finished pipeline results reach
// the lyrics views through limusic's own `lyrics-updated` event, so there is no
// watcher here. The settings panel's English strings live in
// `TtmlFixerSettings.svelte` (upstream's locale files are only touched for the
// one Lyrics Sources blurb, see patches/manifest.json).
import { invoke } from '@tauri-apps/api/core';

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
	/** The TTML Fixer source is switched on in Settings > Lyrics Sources. */
	sourceEnabled: boolean;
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
