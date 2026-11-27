<script lang="ts">
	// TTML Fixer settings (injected by limusic-ttml-sync; not upstream code).
	// English-only strings on purpose: the overlay does not add keys to the
	// upstream locale catalogs. Rendered inside the card SettingsDialog's hook
	// provides: backend URL, auto-sync policy, pipeline status, and a manual
	// "run now" for the playing song.
	import { onMount } from 'svelte';
	import { Button } from '$lib/components/ui/button';
	import { Input } from '$lib/components/ui/input';
	import { Switch } from '$lib/components/ui/switch';
	import * as api from '$lib/api';
	import { playback } from '$lib/player.svelte';
	import { ttmlFixerRunNow, ttmlFixerStatus, type TtmlFixerStatus } from '$lib/ttmlfixer';

	let { settings }: { settings: Record<string, string> } = $props();

	/** "3:21" / "1:02:03" → seconds (same parse as LyricsView). */
	function durationSecs(d?: string): number | undefined {
		if (!d) return undefined;
		const parts = d.split(':').map(Number);
		if (!parts.length || parts.some(Number.isNaN)) return undefined;
		return parts.reduce((a, b) => a * 60 + b, 0);
	}

	// `ttml_fixer_auto`: "off" (never start jobs) | "missing" (only when lyrics
	// are missing or unsynchronized) | "full" (also refine line-level timings).
	const autoMode = $derived(settings.ttml_fixer_auto ?? 'full');
	const autoOn = $derived(autoMode !== 'off');
	const refineOn = $derived(autoMode === 'full');

	let backend = $state('');
	let token = $state('');
	let status = $state<TtmlFixerStatus | null>(null);
	let note = $state('');

	function commitAuto(on: boolean, refine: boolean) {
		const mode = !on ? 'off' : refine ? 'full' : 'missing';
		settings.ttml_fixer_auto = mode;
		void api.setSetting('ttml_fixer_auto', mode);
	}

	function commitBackend() {
		settings.ttml_fixer_backend = backend;
		void api.setSetting('ttml_fixer_backend', backend);
		void load();
	}

	function commitToken() {
		settings.ttml_fixer_token = token;
		void api.setSetting('ttml_fixer_token', token);
		void load();
	}

	async function load() {
		try {
			status = await ttmlFixerStatus();
		} catch {
			status = null;
		}
	}

	onMount(() => {
		backend = settings.ttml_fixer_backend ?? '';
		token = settings.ttml_fixer_token ?? '';
		void load();
		const timer = setInterval(() => void load(), 5000);
		return () => clearInterval(timer);
	});

	async function runNow() {
		const now = playback.now;
		if (!now) return;
		note = '';
		try {
			await ttmlFixerRunNow({
				videoId: now.videoId,
				title: now.title,
				artists: now.artists,
				album: now.album ?? undefined,
				duration:
					durationSecs(now.duration) ?? (playback.duration > 0 ? playback.duration : undefined)
			});
			note = 'Pipeline job started for this song.';
		} catch (e) {
			note = `Could not start the pipeline: ${e}`;
		}
	}

	const statusText = $derived.by(() => {
		if (!status) return 'Backend status unknown.';
		if (!status.reachable) return `Backend unreachable at ${status.backend}.`;
		const models = status.models.models ?? [];
		const notReady = models.filter((m) => m.state !== 'downloaded' && m.state !== 'mock');
		const parts = [`Backend reachable at ${status.backend}.`];
		if (models.length > 0) {
			parts.push(
				notReady.length === 0
					? `All ${models.length} models ready.`
					: `${models.length - notReady.length}/${models.length} models ready.`
			);
		}
		if (status.running.length > 0) {
			parts.push(`Pipeline running for ${status.running.length} song(s).`);
		}
		return parts.join(' ');
	});
</script>

{#if status && !status.sourceEnabled}
	<div data-setting-row class="px-4 py-3.5 text-xs leading-relaxed text-muted-foreground">
		The TTML Fixer source is switched off in Lyrics Sources, so nothing runs automatically and
		its results are not looked up. Switch it back on there to use it.
	</div>
{/if}
<div data-setting-row class="flex items-center justify-between gap-6 px-4 py-3.5">
	<div class="min-w-0">
		<span class="text-sm font-medium">Backend URL</span>
		<p class="mt-1 max-w-prose text-xs leading-relaxed text-muted-foreground">
			Where the word-level TTML pipeline lives. Empty uses the local default:
			http://127.0.0.1:8000.
		</p>
	</div>
	<Input class="w-64 shrink-0" placeholder="default" bind:value={backend} onchange={commitBackend} />
</div>
<div data-setting-row class="flex items-center justify-between gap-6 px-4 py-3.5">
	<div class="min-w-0">
		<span class="text-sm font-medium">API token</span>
		<p class="mt-1 max-w-prose text-xs leading-relaxed text-muted-foreground">
			Bearer token for a backend running in public-instance mode. Leave empty for a local
			backend.
		</p>
	</div>
	<Input
		class="w-64 shrink-0"
		type="password"
		placeholder="(none)"
		bind:value={token}
		onchange={commitToken}
	/>
</div>
<div data-setting-row class="flex items-center justify-between gap-6 px-4 py-3.5">
	<div class="min-w-0">
		<span class="text-sm font-medium">Auto-sync pipeline</span>
		<p class="mt-1 max-w-prose text-xs leading-relaxed text-muted-foreground">
			Start pipeline jobs automatically when lyrics are missing or unsynchronized. Word-level
			lyrics and manually picked sources are never touched.
		</p>
	</div>
	<Switch class="shrink-0" checked={autoOn} onCheckedChange={(on) => commitAuto(on, refineOn)} />
</div>
<div data-setting-row class="flex items-center justify-between gap-6 px-4 py-3.5">
	<div class="min-w-0">
		<span class="text-sm font-medium">Refine line-level lyrics</span>
		<p class="mt-1 max-w-prose text-xs leading-relaxed text-muted-foreground">
			Also refine existing line-level timings to word-level automatically.
		</p>
	</div>
	<Switch
		class="shrink-0"
		disabled={!autoOn}
		checked={refineOn}
		onCheckedChange={(on) => commitAuto(autoOn, on)}
	/>
</div>
<div data-setting-row class="flex items-center justify-between gap-6 px-4 py-3.5">
	<div class="min-w-0">
		<span class="text-sm font-medium">Status</span>
		<p class="mt-1 max-w-prose text-xs leading-relaxed text-muted-foreground">{statusText}</p>
	</div>
	<div class="flex shrink-0 items-center gap-2">
		<Button size="sm" variant="outline" onclick={() => void load()}>Refresh</Button>
		<Button size="sm" onclick={runNow}>Run for this song</Button>
	</div>
</div>
{#if note}
	<div class="px-4 py-3 text-xs text-muted-foreground">{note}</div>
{/if}
