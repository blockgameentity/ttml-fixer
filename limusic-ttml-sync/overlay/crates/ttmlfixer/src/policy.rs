//! Auto-sync policy: when the local pipeline should run, and in which mode.
//!
//! Mirrors the TTML Fixer extension's workflow table: a song whose lyrics are
//! missing gets transcribed, plain lyrics get aligned, line-level timings get
//! refined to word-level, and word-timed lyrics are left untouched. A source
//! the user pinned by hand (or its timing nudged) always wins over the policy.

/// What the auto-sync should do for a song.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// No usable lyrics: download audio, transcribe, align, render TTML.
    Transcribe,
    /// Plain or unsynchronized lyrics supplied: align them to the audio.
    Align,
    /// Line-level timings supplied: refine them to word-level.
    Refine,
}

/// The user's auto-sync setting (`ttml_fixer_auto` in limusic).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoMode {
    /// Never start pipeline jobs automatically (cached results still serve).
    Off,
    /// Only for missing or unsynchronized lyrics; leave line-level lyrics alone.
    Missing,
    /// Also refine line-level timings to word-level.
    Full,
}

impl AutoMode {
    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => AutoMode::Off,
            "missing" => AutoMode::Missing,
            _ => AutoMode::Full,
        }
    }
}

/// What limusic currently shows for the song, reduced to what policy needs.
#[derive(Debug, Clone, Copy, Default)]
pub struct CurrentLyrics {
    /// The source was picked (or nudged) by hand: never override it.
    pub pinned: bool,
    pub instrumental: bool,
    /// Any line carries a cue (limusic's `Lyrics::synced`).
    pub synced: bool,
    /// At least one line carries word timings.
    pub word_synced: bool,
    /// There is readable lyric text at all.
    pub has_text: bool,
}

/// Decide whether the pipeline should run for the current song. `None` = leave
/// the song alone.
pub fn decide(current: Option<&CurrentLyrics>, auto: AutoMode) -> Option<Mode> {
    if auto == AutoMode::Off {
        return None;
    }
    let Some(c) = current else {
        return Some(Mode::Transcribe);
    };
    if c.pinned || c.instrumental || c.word_synced {
        return None;
    }
    if c.synced {
        // Line-level timings: only "full" refines them.
        return (auto == AutoMode::Full).then_some(Mode::Refine);
    }
    if c.has_text {
        return Some(Mode::Align);
    }
    Some(Mode::Transcribe)
}

/// The mode for a manual "run now", which always does *something*.
pub fn force_mode(current: Option<&CurrentLyrics>) -> Mode {
    match current {
        Some(c) if c.has_text && c.synced => Mode::Refine,
        Some(c) if c.has_text => Mode::Align,
        _ => Mode::Transcribe,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_lyrics_always_transcribe() {
        assert_eq!(decide(None, AutoMode::Missing), Some(Mode::Transcribe));
        assert_eq!(decide(None, AutoMode::Full), Some(Mode::Transcribe));
        assert_eq!(decide(None, AutoMode::Off), None);
    }

    #[test]
    fn plain_lyrics_align() {
        let plain = CurrentLyrics {
            has_text: true,
            ..Default::default()
        };
        assert_eq!(decide(Some(&plain), AutoMode::Missing), Some(Mode::Align));
        assert_eq!(decide(Some(&plain), AutoMode::Full), Some(Mode::Align));
    }

    #[test]
    fn line_level_only_refines_in_full_mode() {
        let line_level = CurrentLyrics {
            has_text: true,
            synced: true,
            ..Default::default()
        };
        assert_eq!(
            decide(Some(&line_level), AutoMode::Full),
            Some(Mode::Refine)
        );
        assert_eq!(decide(Some(&line_level), AutoMode::Missing), None);
    }

    #[test]
    fn word_synced_pinned_and_instrumental_are_untouched() {
        for current in [
            CurrentLyrics {
                word_synced: true,
                synced: true,
                has_text: true,
                ..Default::default()
            },
            CurrentLyrics {
                pinned: true,
                has_text: true,
                ..Default::default()
            },
            CurrentLyrics {
                instrumental: true,
                ..Default::default()
            },
        ] {
            assert_eq!(decide(Some(&current), AutoMode::Full), None);
        }
    }

    #[test]
    fn force_mode_never_skips() {
        assert_eq!(force_mode(None), Mode::Transcribe);
        assert_eq!(
            force_mode(Some(&CurrentLyrics::default())),
            Mode::Transcribe
        );
        let plain = CurrentLyrics {
            has_text: true,
            ..Default::default()
        };
        assert_eq!(force_mode(Some(&plain)), Mode::Align);
        let line_level = CurrentLyrics {
            has_text: true,
            synced: true,
            ..Default::default()
        };
        assert_eq!(force_mode(Some(&line_level)), Mode::Refine);
    }

    #[test]
    fn parses_setting_values() {
        assert_eq!(AutoMode::parse("off"), AutoMode::Off);
        assert_eq!(AutoMode::parse("Missing"), AutoMode::Missing);
        assert_eq!(AutoMode::parse(""), AutoMode::Full);
        assert_eq!(AutoMode::parse("full"), AutoMode::Full);
    }
}
