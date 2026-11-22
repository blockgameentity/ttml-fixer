//! TTML Fixer integration (injected by limusic-ttml-sync; not upstream code).
//!
//! Two halves:
//!
//! * [`ask`] — the `ttmlfixer` lyrics provider's fetch: serves word-timed
//!   results the local pipeline already produced (fast recording-id lookup),
//!   and answers "nothing" otherwise so the normal provider chain continues.
//! * [`maybe_autosync`] — policy hook called after every `get_lyrics`: when the
//!   song's lyrics are missing, plain, or only line-timed (and the user has not
//!   pinned a source by hand), submits a pipeline job in the background. When
//!   it completes, the result is written into the lyrics cache and a
//!   [`LYRICS_READY_EVENT`] event tells the UI to re-render.
//!
//! Plus the two `ttml_fixer_*` commands behind the settings panel.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::json;
use tauri::{AppHandle, Emitter, State};

use ttmlfixer::{AutoMode, BackendClient, CurrentLyrics, Mode, RecStatus, Sentence, SubmitBody};

use crate::lyrics::{Lyrics, LyricsRequest};
use crate::state::AppState;

/// Emitted with `{ videoId, lyrics }` when a pipeline job finishes and the
/// lyrics cache has been updated. The UI refetches/replaces the visible lyrics.
pub const LYRICS_READY_EVENT: &str = "ttml-fixer-lyrics-ready";

/// Poll cadence and patience for one pipeline job (download + ASR + alignment).
const POLL_EVERY: Duration = Duration::from_secs(3);
const MAX_POLLS: u32 = 400; // ~20 minutes
const MAX_CONSECUTIVE_ERRORS: u32 = 20; // ~1 minute of failing polls

/// Video ids with a pipeline job in flight in this process.
static RUNNING: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Everything the background job needs about the song, snapshotted before the
/// command hands its request off to the lyrics chain.
pub struct RequestSnapshot {
    pub video_id: String,
    pub title: String,
    pub artists: String,
    pub album: Option<String>,
    pub duration: Option<f64>,
    /// The call came from the source picker's preview: never start jobs for it.
    pub preview: bool,
}

fn setting(state: &AppState, key: &str) -> Option<String> {
    state.db.get_setting(key)
}

/// The configured backend URL, falling back to the loopback default.
fn backend_url(state: &AppState) -> String {
    setting(state, "ttml_fixer_backend")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| ttmlfixer::DEFAULT_BACKEND_URL.to_owned())
}

/// The configured bearer token, for a backend in public-instance mode.
fn backend_token(state: &AppState) -> Option<String> {
    setting(state, "ttml_fixer_token")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Reduce what limusic currently shows to what the policy needs.
fn current_snapshot(lyrics: Option<&Lyrics>) -> CurrentLyrics {
    let Some(l) = lyrics else { return CurrentLyrics::default() };
    CurrentLyrics {
        pinned: l.pinned,
        instrumental: l.instrumental,
        synced: l.synced,
        word_synced: l
            .lines
            .iter()
            .any(|line| line.words.as_ref().is_some_and(|w| !w.is_empty())),
        has_text: l.lines.iter().any(|line| !line.text.trim().is_empty()),
    }
}

/// Plain text of the current lyrics (align-mode input).
fn plain_text(lyrics: &Lyrics) -> String {
    lyrics
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Line-level timings of the current lyrics (refine-mode input).
fn sentences_from(lyrics: &Lyrics) -> Vec<Sentence> {
    lyrics
        .lines
        .iter()
        .filter_map(|line| {
            let start_ms = line.time_ms?;
            let end_ms = line.end_time_ms.unwrap_or(start_ms + 3000).max(start_ms + 1);
            Some(Sentence { text: line.text.clone(), start_ms, end_ms })
        })
        .collect()
}

fn load_cached(db: &crate::db::Db, video_id: &str) -> Option<Lyrics> {
    let Some(Some(json)) = db.get_lyrics(video_id, crate::db::now_secs(), i64::MAX) else {
        return None;
    };
    serde_json::from_str(&json).ok()
}

fn mark_running(video_id: &str) -> bool {
    let mut guard = RUNNING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.get_or_insert_with(HashSet::new).insert(video_id.to_owned())
}

fn unmark_running(video_id: &str) {
    let mut guard = RUNNING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(set) = guard.as_mut() {
        set.remove(video_id);
    }
}

/// The `ttmlfixer` provider arm (see `lyrics.rs::ask`): the latest completed
/// pipeline result for this recording, or nothing. Transport errors are
/// reported as `Err` so a dead backend cannot poison the lyrics cache.
pub async fn ask(state: &AppState, req: &LyricsRequest) -> Result<Option<Lyrics>, String> {
    let client = BackendClient::new(&backend_url(state), backend_token(state));
    match client.result_by_recording(&req.video_id).await? {
        RecStatus::Completed(result) => {
            let value =
                ttmlfixer::wire_to_lyrics_json(&result).ok_or_else(|| "result has no words")?;
            let lyrics: Lyrics = serde_json::from_value(value).map_err(|e| e.to_string())?;
            Ok(Some(lyrics))
        }
        _ => Ok(None),
    }
}

/// Policy hook for `commands::get_lyrics`: start a pipeline job for this song
/// when its lyrics deserve it and none is running yet. Never blocks the
/// command; the result arrives via [`LYRICS_READY_EVENT`] later.
pub fn maybe_autosync(state: &AppState, snap: RequestSnapshot, current: Option<&Lyrics>) {
    if snap.preview || crate::local::is_local_song(&snap.video_id) {
        return;
    }
    let auto = AutoMode::parse(&setting(state, "ttml_fixer_auto").unwrap_or_default());
    let Some(mode) = ttmlfixer::decide(Some(&current_snapshot(current)), auto) else {
        return;
    };
    spawn_job(state, snap, current.cloned(), mode);
}

fn spawn_job(state: &AppState, snap: RequestSnapshot, current: Option<Lyrics>, mode: Mode) {
    if !mark_running(&snap.video_id) {
        return; // one job per song at a time
    }
    let db = state.db.clone();
    let app: AppHandle = state.app.clone();
    let base = backend_url(state);
    let token = backend_token(state);
    let video_id = snap.video_id.clone();
    tauri::async_runtime::spawn(async move {
        match run_job(&base, token.as_deref(), &snap, current.as_ref(), mode).await {
            Ok(Some(lyrics)) => {
                if let Ok(json) = serde_json::to_string(&lyrics) {
                    db.put_lyrics(&video_id, Some(&json), crate::db::now_secs());
                }
                let _ = app.emit(LYRICS_READY_EVENT, json!({ "videoId": video_id, "lyrics": lyrics }));
            }
            Ok(None) => {}
            Err(e) => {
                tracing::debug!(video_id = %video_id, error = %e, "ttml-fixer job failed")
            }
        }
        unmark_running(&video_id);
    });
}

/// Submit one pipeline job and wait it out. Returns the finished lyrics.
async fn run_job(
    base: &str,
    token: Option<&str>,
    snap: &RequestSnapshot,
    current: Option<&Lyrics>,
    mode: Mode,
) -> Result<Option<Lyrics>, String> {
    let client = BackendClient::new(base, token.map(str::to_owned));
    let body = SubmitBody {
        title: snap.title.clone(),
        artist: snap.artists.clone(),
        album: snap.album.clone(),
        duration_ms: snap.duration.map(|secs| (secs * 1000.0).round() as i64),
        lyrics: (mode == Mode::Align).then(|| current.map(plain_text)).flatten(),
        sentences: (mode == Mode::Refine).then(|| current.map(sentences_from)).flatten(),
        recording_id: snap.video_id.clone(),
    };
    let job_id = client.submit_search(&body).await?;

    let mut errors = 0u32;
    for _ in 0..MAX_POLLS {
        tokio::time::sleep(POLL_EVERY).await;
        match client.job_status(&job_id).await {
            Ok(result) => {
                errors = 0;
                match result.status.as_str() {
                    "completed" => {
                        let value = ttmlfixer::wire_to_lyrics_json(&result)
                            .ok_or_else(|| "pipeline result has no words")?;
                        let lyrics: Lyrics =
                            serde_json::from_value(value).map_err(|e| e.to_string())?;
                        return Ok(Some(lyrics));
                    }
                    "failed" => {
                        return Err(result.error.unwrap_or_else(|| "pipeline failed".to_owned()))
                    }
                    _ => continue,
                }
            }
            Err(e) => {
                errors += 1;
                if errors >= MAX_CONSECUTIVE_ERRORS {
                    return Err(e);
                }
            }
        }
    }
    Err("timed out waiting for the pipeline".to_owned())
}

/// Settings panel: backend reachability, model state, and in-flight jobs.
#[tauri::command]
pub async fn ttml_fixer_status(
    state: State<'_, Arc<AppState>>,
) -> Result<serde_json::Value, String> {
    let base = backend_url(&state);
    let client = BackendClient::new(&base, backend_token(&state));
    let reachable = client.health().await;
    let models = if reachable {
        client.models_status().await.unwrap_or_else(|e| json!({ "error": e }))
    } else {
        json!({ "error": "backend unreachable" })
    };
    let running = {
        let guard = RUNNING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.as_ref().map(|s| s.iter().cloned().collect::<Vec<_>>()).unwrap_or_default()
    };
    Ok(json!({
        "backend": base,
        "reachable": reachable,
        "models": models,
        "running": running,
    }))
}

/// Settings panel: run the pipeline for the current song now, regardless of
/// auto-sync policy (refining whatever lyrics it currently has).
#[tauri::command]
pub async fn ttml_fixer_run_now(
    state: State<'_, Arc<AppState>>,
    video_id: String,
    title: String,
    artists: String,
    album: Option<String>,
    duration: Option<f64>,
) -> Result<(), String> {
    if crate::local::is_local_song(&video_id) {
        return Err("local songs are not supported by the pipeline yet".to_owned());
    }
    let snap = RequestSnapshot { video_id, title, artists, album, duration, preview: false };
    let current = load_cached(&state.db, &snap.video_id);
    let mode = ttmlfixer::force_mode(Some(&current_snapshot(current.as_ref())));
    spawn_job(&state, snap, current, mode);
    Ok(())
}
