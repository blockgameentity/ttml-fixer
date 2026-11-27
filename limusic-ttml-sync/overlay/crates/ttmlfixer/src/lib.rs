//! `ttmlfixer` — TTML Fixer pipeline provider for limusic.
//!
//! Injected into limusic by `limusic-ttml-sync` (see `overlay/src-tauri/src/ttml_fixer.rs`
//! for the limusic-side glue); kept self-contained so it can
//! be unit-tested standalone and compiled as a plain limusic workspace member.
//!
//! The crate owns everything that does not touch limusic types:
//!
//! * [`client`] — the local TTML Fixer backend HTTP API (job submission, the
//!   recording-id result lookup, status polling).
//! * [`ttml`] — a deterministic parser for the word-level TTML the backend
//!   pipeline renders (`<p>` lines of `<span>` words, milliseconds).
//! * [`convert`] — backend results mapped to the exact `Lyrics` JSON shape
//!   limusic's `src-tauri/src/lyrics.rs` deserializes.
//! * [`policy`] — when the auto-sync pipeline should run (missing, plain, or
//!   line-level lyrics), in which mode (transcribe, align, refine), and whether
//!   a finished result may replace what the cache holds now.
//! * [`jobs`] — one pipeline job per song at a time, with a retry cooldown
//!   after a failure.

pub mod client;
pub mod convert;
pub mod jobs;
pub mod policy;
pub mod ttml;

pub use client::{BackendClient, RecStatus, Sentence, SubmitBody, WireResult, WireWord};
pub use convert::{lines_to_lyrics_json, wire_to_lyrics_json};
pub use jobs::{JobTracker, Refused, RETRY_AFTER};
pub use policy::{decide, force_mode, may_store, AutoMode, CurrentLyrics, Mode};
pub use ttml::{parse_ttml, Line, Word};

/// Default TTML Fixer backend address.
///
/// Both profiles target the local FastAPI service on the loopback address
/// (`uv run uvicorn ttml_fixer.main:app` in `backend/`). Point the
/// `ttml_fixer_backend` setting at a remote deployment deliberately; a backend
/// running with `TTML_FIXER_PUBLIC_INSTANCE=true` also needs the
/// `ttml_fixer_token` bearer token.
pub const DEFAULT_BACKEND_URL: &str = "http://127.0.0.1:8000";

/// The id this provider reports in limusic's provider list and `Lyrics::provider`.
pub const PROVIDER_ID: &str = "ttmlfixer";

/// Attribution shown in limusic's lyrics footer and settings.
pub const PROVIDER_NAME: &str = "TTML Fixer";
