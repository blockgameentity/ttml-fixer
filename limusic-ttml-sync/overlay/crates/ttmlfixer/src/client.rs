//! HTTP client for the local TTML Fixer backend (FastAPI, `/api`).
//!
//! Only the endpoints the limusic integration needs:
//!
//! * `POST /api/sync-from-search` — start a metadata-driven pipeline job.
//! * `GET /api/status/{job_id}` — poll a job to completion.
//! * `GET /api/result-by-recording/{recording_id}` — the fast path: the latest
//!   completed result for a recording (keyed by the YouTube video id the
//!   integration passes as `provider_recording_id`), or its in-flight job.
//! * `GET /health` and `GET /api/models/status` — for the settings panel.

use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};

use crate::ttml::Word;

/// One supplied sentence with its line-level timing (refine mode input).
#[derive(Debug, Clone, Serialize)]
pub struct Sentence {
    pub text: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// The payload for `POST /api/sync-from-search` (`SyncFromSearchRequest`).
#[derive(Debug, Clone, Default)]
pub struct SubmitBody {
    pub title: String,
    /// Limusic's `artists` string (already joined for display).
    pub artist: String,
    pub album: Option<String>,
    pub duration_ms: Option<i64>,
    /// Plain lyric text for align mode.
    pub lyrics: Option<String>,
    /// Line-level timings for refine mode.
    pub sentences: Option<Vec<Sentence>>,
    /// Stable recording identity: the YouTube video id.
    pub recording_id: String,
}

impl SubmitBody {
    /// The request JSON. Field names follow `SyncFromSearchRequest`; the
    /// recording id travels in `track_context.provider_recording_id`.
    pub fn to_json(&self) -> Value {
        let artists = if self.artist.trim().is_empty() {
            Vec::new()
        } else {
            vec![self.artist.clone()]
        };
        json!({
            "title": self.title,
            "artist": self.artist,
            "artists": artists,
            "album": self.album,
            "duration_ms": self.duration_ms,
            "lyrics": self.lyrics,
            "sentences": self.sentences,
            "track_context": {
                "provider_recording_id": self.recording_id,
                "title": self.title,
                "artists": artists,
                "album": self.album,
                "duration_ms": self.duration_ms,
            },
        })
    }
}

/// A single word timing as the backend reports it (`WordTiming`).
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct WireWord {
    #[serde(default)]
    pub word: String,
    #[serde(default)]
    pub start_ms: u64,
    #[serde(default)]
    pub end_ms: u64,
    #[serde(default)]
    pub is_sung: Option<bool>,
    #[serde(default)]
    pub token_state: Option<String>,
}

impl WireWord {
    pub fn to_word(&self) -> Word {
        Word {
            text: self.word.clone(),
            start_ms: self.start_ms,
            end_ms: self.end_ms,
        }
    }
}

/// A `ProcessingResult` as the backend serializes it (subset we consume).
#[derive(Debug, Clone, Default, serde::Deserialize)]
pub struct WireResult {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub ttml_content: Option<String>,
    #[serde(default)]
    pub words: Vec<WireWord>,
    #[serde(default)]
    pub error: Option<String>,
}

/// What the recording-id lookup returned.
#[derive(Debug, Clone)]
pub enum RecStatus {
    /// The recording has never been processed.
    None,
    /// A job is running for it.
    Running { job_id: String, status: String },
    /// A completed result is available.
    Completed(WireResult),
}

/// Timeout for the provider fast path (limusic gives providers ~10s total).
const FAST_TIMEOUT: Duration = Duration::from_millis(1500);
/// Timeout for control calls (submit, poll, status).
const SLOW_TIMEOUT: Duration = Duration::from_secs(10);

/// Thin async client. Errors are strings: this is best-effort plumbing where a
/// transport failure means "provider unavailable", never a user-visible error.
pub struct BackendClient {
    base: String,
    /// Bearer token for a public-instance backend; `None` for a local one.
    token: Option<String>,
    http: reqwest::Client,
}

impl BackendClient {
    /// `base_url` without a trailing slash (one is trimmed if present).
    ///
    /// `token` is the optional bearer credential required by a backend running
    /// with `TTML_FIXER_PUBLIC_INSTANCE=true`. An empty token means "no
    /// Authorization header", which is what a loopback backend expects.
    pub fn new(base_url: &str, token: Option<String>) -> Self {
        let base = base_url.trim().trim_end_matches('/').to_owned();
        let base = if base.is_empty() {
            crate::DEFAULT_BACKEND_URL.to_owned()
        } else {
            base
        };
        let token = token
            .map(|value| value.trim().to_owned())
            .filter(|v| !v.is_empty());
        let http = reqwest::Client::builder().build().unwrap_or_default();
        Self { base, token, http }
    }

    /// Attach the bearer credential, when one is configured.
    fn authorized(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.token.as_deref() {
            Some(token) => request.bearer_auth(token),
            None => request,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base
    }

    /// Is the backend reachable? Never fails: `false` on any transport error.
    pub async fn health(&self) -> bool {
        self.authorized(self.http.get(format!("{}/health", self.base)))
            .timeout(FAST_TIMEOUT)
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    }

    /// `GET /api/models/status` for the settings panel.
    pub async fn models_status(&self) -> Result<Value, String> {
        let resp = self
            .authorized(self.http.get(format!("{}/api/models/status", self.base)))
            .timeout(SLOW_TIMEOUT)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("models status: HTTP {}", resp.status()));
        }
        resp.json::<Value>().await.map_err(|e| e.to_string())
    }

    /// `GET /api/result-by-recording/{recording_id}`. 404 maps to [`RecStatus::None`].
    pub async fn result_by_recording(&self, recording_id: &str) -> Result<RecStatus, String> {
        // Encode the id: it is client-supplied and must never be able to add a
        // path segment, a query, or a traversal to the request URL.
        let url = format!(
            "{}/api/result-by-recording/{}",
            self.base,
            encode_path_segment(recording_id)
        );
        let resp = self
            .authorized(self.http.get(url))
            .timeout(FAST_TIMEOUT)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if resp.status().as_u16() == 404 {
            return Ok(RecStatus::None);
        }
        if !resp.status().is_success() {
            return Err(format!("result lookup: HTTP {}", resp.status()));
        }
        let value = resp.json::<Value>().await.map_err(|e| e.to_string())?;
        parse_rec_status(value)
    }

    /// `POST /api/sync-from-search`. Returns the new job's id.
    pub async fn submit_search(&self, body: &SubmitBody) -> Result<String, String> {
        let resp = self
            .authorized(
                self.http
                    .post(format!("{}/api/sync-from-search", self.base)),
            )
            .timeout(SLOW_TIMEOUT)
            .json(&body.to_json())
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("submit: HTTP {}", resp.status()));
        }
        let value = resp.json::<Value>().await.map_err(|e| e.to_string())?;
        value
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| "submit: response has no job id".to_owned())
    }

    /// `GET /api/status/{job_id}` (the full `ProcessingResult`).
    pub async fn job_status(&self, job_id: &str) -> Result<WireResult, String> {
        let resp = self
            .authorized(self.http.get(format!(
                "{}/api/status/{}",
                self.base,
                encode_path_segment(job_id)
            )))
            .timeout(SLOW_TIMEOUT)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("job status: HTTP {}", resp.status()));
        }
        resp.json::<WireResult>().await.map_err(|e| e.to_string())
    }
}

/// Percent-encode one URL path segment.
///
/// Ids reach this client from track metadata and job responses, so they must
/// never be able to introduce a path separator, a query, or a fragment into
/// the request URL.
fn encode_path_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Parse a `/api/result-by-recording` body. Pure, so it is unit-tested directly.
pub fn parse_rec_status(value: Value) -> Result<RecStatus, String> {
    match value.get("state").and_then(Value::as_str) {
        Some("completed") => {
            let result = value
                .get("result")
                .cloned()
                .ok_or_else(|| "completed response has no result".to_owned())?;
            let wire: WireResult = serde_json::from_value(result).map_err(|e| e.to_string())?;
            Ok(RecStatus::Completed(wire))
        }
        Some("running") => Ok(RecStatus::Running {
            job_id: value
                .get("job_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            status: value
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        }),
        Some("none") => Ok(RecStatus::None),
        other => Err(format!("unrecognized lookup state: {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_body_carries_recording_id_and_inputs() {
        let body = SubmitBody {
            title: "Song".into(),
            artist: "Artist".into(),
            album: Some("Album".into()),
            duration_ms: Some(180_000),
            lyrics: Some("hello world".into()),
            sentences: None,
            recording_id: "vid123".into(),
        };
        let value = body.to_json();
        assert_eq!(value["title"], "Song");
        assert_eq!(value["duration_ms"], 180_000);
        assert_eq!(value["track_context"]["provider_recording_id"], "vid123");
        assert_eq!(value["artists"][0], "Artist");
    }

    #[test]
    fn submit_body_omits_nothing_when_empty() {
        let value = SubmitBody {
            recording_id: "v".into(),
            ..Default::default()
        }
        .to_json();
        assert!(value["artists"].as_array().unwrap().is_empty());
        assert!(value["lyrics"].is_null());
    }

    #[test]
    fn parses_rec_status_shapes() {
        let completed = json!({
            "state": "completed",
            "result": {"id": "j1", "status": "completed", "ttml_content": "<tt />", "words": []}
        });
        match parse_rec_status(completed).unwrap() {
            RecStatus::Completed(w) => assert_eq!(w.id, "j1"),
            _ => panic!("expected completed"),
        }

        let running = json!({"state": "running", "job_id": "j2", "status": "downloading"});
        match parse_rec_status(running).unwrap() {
            RecStatus::Running { job_id, status } => {
                assert_eq!(job_id, "j2");
                assert_eq!(status, "downloading");
            }
            _ => panic!("expected running"),
        }

        assert!(matches!(
            parse_rec_status(json!({"state": "none"})).unwrap(),
            RecStatus::None
        ));
        assert!(parse_rec_status(json!({"state": "??"})).is_err());
        assert!(parse_rec_status(json!({"state": "completed"})).is_err());
    }

    #[test]
    fn client_trims_trailing_slash() {
        let client = BackendClient::new("http://127.0.0.1:8000/", None);
        assert_eq!(client.base_url(), "http://127.0.0.1:8000");
    }

    #[test]
    fn client_ignores_a_blank_token() {
        let client = BackendClient::new("http://127.0.0.1:8000", Some("   ".to_owned()));
        assert!(client.token.is_none(), "a blank token must not send Bearer");
        let client = BackendClient::new("http://127.0.0.1:8000", Some(" abc ".to_owned()));
        assert_eq!(client.token.as_deref(), Some("abc"));
    }

    #[test]
    fn path_segments_cannot_escape_the_route() {
        assert_eq!(encode_path_segment("dQw4w9WgXcQ"), "dQw4w9WgXcQ");
        assert_eq!(encode_path_segment("../etc/passwd"), "..%2Fetc%2Fpasswd");
        assert_eq!(encode_path_segment("a?b=c#d"), "a%3Fb%3Dc%23d");
        assert_eq!(encode_path_segment("a b"), "a%20b");
    }

    #[test]
    fn wire_word_maps_to_plain_word() {
        let w = WireWord {
            word: "hi".into(),
            start_ms: 1,
            end_ms: 2,
            ..Default::default()
        };
        let plain = w.to_word();
        assert_eq!(plain.text, "hi");
        assert_eq!(plain.end_ms, 2);
    }
}
