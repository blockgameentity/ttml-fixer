//! In-flight and recently-failed pipeline jobs, per song.
//!
//! limusic asks for a song's lyrics from several views at once (the lyrics
//! tab, the line under the cover, the mini player), and again on every
//! `lyrics-updated`. Without bookkeeping each of those asks could start its
//! own pipeline job, and a dead backend would be retried on every song change.
//! The tracker enforces two rules:
//!
//! * one job per song at a time;
//! * after a job *fails*, automatic starts for that song wait [`RETRY_AFTER`].
//!   A manual "run now" is never held back by that cooldown.
//!
//! Time is passed in so the rules are unit-testable without sleeping.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// How long automatic starts are suppressed after a failed job.
pub const RETRY_AFTER: Duration = Duration::from_secs(10 * 60);

/// Keeps the failure map from growing without bound over a long session.
const MAX_REMEMBERED_FAILURES: usize = 512;

/// Why [`JobTracker::try_start`] refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// A job for this song is already in flight.
    Running,
    /// A recent failure; automatic starts wait until the cooldown passes.
    CoolingDown,
}

#[derive(Debug, Default)]
pub struct JobTracker {
    running: HashSet<String>,
    failed_at: HashMap<String, Instant>,
}

impl JobTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Claim the song for a job. `manual` starts ignore (and clear) the
    /// failure cooldown; they still refuse a song that is already running.
    pub fn try_start(&mut self, id: &str, now: Instant, manual: bool) -> Result<(), Refused> {
        if self.running.contains(id) {
            return Err(Refused::Running);
        }
        if manual {
            self.failed_at.remove(id);
        } else if let Some(&at) = self.failed_at.get(id) {
            if now.saturating_duration_since(at) < RETRY_AFTER {
                return Err(Refused::CoolingDown);
            }
            self.failed_at.remove(id);
        }
        self.running.insert(id.to_owned());
        Ok(())
    }

    /// Release the song. A failed job starts the retry cooldown.
    pub fn finish(&mut self, id: &str, failed: bool, now: Instant) {
        self.running.remove(id);
        if !failed {
            self.failed_at.remove(id);
            return;
        }
        if self.failed_at.len() >= MAX_REMEMBERED_FAILURES {
            self.failed_at.retain(|_, at| now.saturating_duration_since(*at) < RETRY_AFTER);
        }
        if self.failed_at.len() < MAX_REMEMBERED_FAILURES {
            self.failed_at.insert(id.to_owned(), now);
        }
    }

    /// Songs with a job in flight, sorted for stable display.
    pub fn running(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.running.iter().cloned().collect();
        ids.sort();
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_job_per_song() {
        let t0 = Instant::now();
        let mut jobs = JobTracker::new();
        assert_eq!(jobs.try_start("a", t0, false), Ok(()));
        assert_eq!(jobs.try_start("a", t0, false), Err(Refused::Running));
        assert_eq!(jobs.try_start("a", t0, true), Err(Refused::Running));
        assert_eq!(jobs.try_start("b", t0, false), Ok(()));
        assert_eq!(jobs.running(), vec!["a".to_owned(), "b".to_owned()]);
        jobs.finish("a", false, t0);
        assert_eq!(jobs.try_start("a", t0, false), Ok(()));
    }

    #[test]
    fn failure_blocks_automatic_retries_until_the_cooldown_passes() {
        let t0 = Instant::now();
        let mut jobs = JobTracker::new();
        jobs.try_start("a", t0, false).unwrap();
        jobs.finish("a", true, t0);

        let soon = t0 + Duration::from_secs(30);
        assert_eq!(jobs.try_start("a", soon, false), Err(Refused::CoolingDown));
        // Other songs are unaffected.
        assert_eq!(jobs.try_start("b", soon, false), Ok(()));

        let later = t0 + RETRY_AFTER + Duration::from_secs(1);
        assert_eq!(jobs.try_start("a", later, false), Ok(()));
    }

    #[test]
    fn manual_run_ignores_and_clears_the_cooldown() {
        let t0 = Instant::now();
        let mut jobs = JobTracker::new();
        jobs.try_start("a", t0, false).unwrap();
        jobs.finish("a", true, t0);
        assert_eq!(jobs.try_start("a", t0, true), Ok(()));
        jobs.finish("a", false, t0);
        assert_eq!(jobs.try_start("a", t0, false), Ok(()), "cooldown cleared");
    }

    #[test]
    fn success_clears_an_earlier_failure() {
        let t0 = Instant::now();
        let mut jobs = JobTracker::new();
        jobs.try_start("a", t0, false).unwrap();
        jobs.finish("a", true, t0);
        jobs.try_start("a", t0, true).unwrap();
        jobs.finish("a", false, t0);
        assert_eq!(jobs.try_start("a", t0, false), Ok(()));
    }

    #[test]
    fn remembered_failures_are_bounded() {
        let t0 = Instant::now();
        let mut jobs = JobTracker::new();
        for i in 0..(MAX_REMEMBERED_FAILURES + 50) {
            let id = format!("song{i}");
            jobs.try_start(&id, t0, false).unwrap();
            jobs.finish(&id, true, t0);
        }
        assert!(jobs.failed_at.len() <= MAX_REMEMBERED_FAILURES);
    }
}
