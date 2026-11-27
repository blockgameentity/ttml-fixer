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
//!   it completes, the result is written into the lyrics cache and limusic's
//!   own `lyrics-updated` event tells every lyrics view (the tab, the line
//!   under the cover, the mini player) to ask again and re-render.
//!
//! Plus the two `ttml_fixer_*` commands behind the settings panel.
//!
//! Safety rules, all enforced here rather than in the UI:
//!
//! * a source picked or nudged by hand is never replaced (the cache row is
//!   re-read when the job finishes, since the user can act while it runs);
//! * one job per song at a time, and a failed song waits before an automatic
//!   retry (`ttmlfixer::JobTracker`), so a dead backend is not hammered on
//!   every song change or `lyrics-updated`;
//! * switching the "TTML Fixer" source off in Settings > Lyrics Sources also
//!   switches auto-sync off;
//! * a music video that YouTube pairs with a song shows the *song's* lyrics
//!   moved onto the video's timing (`lyrics.rs::on_video`), so a job keyed by
//!   the video id would be wasted: those are skipped and run on the song.

use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;
use tauri::{AppHandle, Emitter, Manager, State};

use ttmlfixer::{
    AutoMode, BackendClient, CurrentLyrics, JobTracker, Mode, RecStatus, Refused, Sentence,
    SubmitBody,
};

use crate::lyrics::{Lyrics, LyricsRequest};
use crate::state::AppState;

/// limusic's own "this song's cached lyrics changed" event (payload: the video
/// id). Reusing it keeps every lyrics view in step without patching any of them.
const LYRICS_UPDATED_EVENT: &str = "lyrics-updated";

/// Poll cadence and patience for one pipeline job (download + ASR + alignment).
const POLL_EVERY: Duration = Duration::from_secs(3);
const MAX_POLLS: u32 = 400; // ~20 minutes
const MAX_CONSECUTIVE_ERRORS: u32 = 20; // ~1 minute of failing polls

/// Jobs in flight and recent failures in this process.
static JOBS: LazyLock<Mutex<JobTracker>> = LazyLock::new(|| Mutex::new(JobTracker::new()));

fn jobs() -> std::sync::MutexGuard<'static, JobTracker> {
    JOBS.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Everything the background job needs about the song, snapshotted before the
/// command hands its request off to the lyrics chain.
pub struct RequestSnapshot {
    pub video_id: String,
    pub title: String,
    pub artists: String,
    pub album: Option<String>,
    pub duration: Option<f64>,
    /// The call was not for the song's own lyrics (a source preview from the
    /// picker, or a title typed there): never start jobs for it.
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
    setting(state, "ttml_fixer_token").map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

/// The "TTML Fixer" source is switched on in Settings > Lyrics Sources.
fn source_enabled(state: &AppState) -> bool {
    crate::lyrics::provider_order(setting(state, "lyrics_providers").as_deref())
        .iter()
        .any(|(id, on)| *id == ttmlfixer::PROVIDER_ID && *on)
}

/// Reduce what limusic currently shows to what the policy needs.
fn current_snapshot(lyrics: Option<&Lyrics>) -> CurrentLyrics {
    let Some(l) = lyrics else { return CurrentLyrics::default() };
    CurrentLyrics {
        pinned: l.pinned,
        instrumental: l.instrumental,
        synced: l.synced,
        word_synced: l.lines.iter().any(|line| line.words.as_ref().is_some_and(|w| !w.is_empty())),
        has_text: l.lines.iter().any(|line| !line.text.trim().is_empty()),
    }
}

/// Plain text of the current lyrics (align-mode input).
fn plain_text(lyrics: &Lyrics) -> String {
    lyrics.lines.iter().map(|line| line.text.as_str()).collect::<Vec<_>>().join("\n")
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

/// The cached row for a song (a cached "no lyrics" verdict reads as `None`).
fn load_cached(db: &crate::db::Db, video_id: &str) -> Option<Lyrics> {
    let Some(Some(json)) = db.get_lyrics(video_id, crate::db::now_secs(), i64::MAX) else {
        return None;
    };
    serde_json::from_str(&json).ok()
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
/// command; the result arrives via `lyrics-updated` later.
pub fn maybe_autosync(state: &AppState, snap: RequestSnapshot, current: Option<&Lyrics>) {
    if snap.preview || crate::local::is_local_song(&snap.video_id) || !source_enabled(state) {
        return;
    }
    let auto = AutoMode::parse(&setting(state, "ttml_fixer_auto").unwrap_or_default());
    let Some(mode) = ttmlfixer::decide(Some(&current_snapshot(current)), auto) else {
        return;
    };
    // Refused = already running, or cooling down after a failure: both are fine.
    let _ = spawn_job(state, snap, current.cloned(), mode, false);
}

/// Claim the song and run the job in the background. `manual` marks an
/// explicit "run now": it skips the failure cooldown and may replace
/// word-timed lyrics (never a hand-picked source).
fn spawn_job(
    state: &AppState,
    snap: RequestSnapshot,
    current: Option<Lyrics>,
    mode: Mode,
    manual: bool,
) -> Result<(), Refused> {
    jobs().try_start(&snap.video_id, Instant::now(), manual)?;
    let db = state.db.clone();
    let app: AppHandle = state.app.clone();
    let base = backend_url(state);
    let token = backend_token(state);
    tauri::async_runtime::spawn(async move {
        let video_id = snap.video_id.clone();
        let mut failed = false;
        if app.state::<Arc<AppState>>().video_twin(&video_id).await.is_some() {
            tracing::debug!(video_id = %video_id, "ttml-fixer: music video, left to its song");
        } else {
            match run_job(&base, token.as_deref(), &snap, current.as_ref(), mode).await {
                Ok(Some(lyrics)) => store_result(&db, &app, &video_id, lyrics, manual),
                Ok(None) => {}
                Err(e) => {
                    failed = true;
                    tracing::debug!(video_id = %video_id, error = %e, "ttml-fixer job failed");
                }
            }
        }
        jobs().finish(&video_id, failed, Instant::now());
    });
    Ok(())
}

/// Write a finished result into the lyrics cache and tell the views, unless
/// the cache moved on while the job ran (see [`ttmlfixer::may_store`]).
fn store_result(db: &crate::db::Db, app: &AppHandle, video_id: &str, lyrics: Lyrics, manual: bool) {
    let now = load_cached(db, video_id);
    // No cached row reads as a default snapshot: unpinned, nothing timed.
    if !ttmlfixer::may_store(Some(&current_snapshot(now.as_ref())), manual) {
        tracing::debug!(video_id = %video_id, "ttml-fixer: result dropped, lyrics changed meanwhile");
        return;
    }
    let Ok(json) = serde_json::to_string(&lyrics) else { return };
    db.put_lyrics(video_id, Some(&json), crate::db::now_secs());
    let _ = app.emit(LYRICS_UPDATED_EVENT, video_id);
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
    Ok(json!({
        "backend": base,
        "reachable": reachable,
        "models": models,
        "running": jobs().running(),
        "sourceEnabled": source_enabled(&state),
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
    if state.video_twin(&video_id).await.is_some() {
        return Err(
            "this is a music video paired with a song: its lyrics are the song's, so run the \
             pipeline on the song version"
                .to_owned(),
        );
    }
    let snap = RequestSnapshot { video_id, title, artists, album, duration, preview: false };
    let current = load_cached(&state.db, &snap.video_id);
    let mode = ttmlfixer::force_mode(Some(&current_snapshot(current.as_ref())));
    spawn_job(&state, snap, current, mode, true)
        .map_err(|_| "a pipeline job is already running for this song".to_owned())
}
