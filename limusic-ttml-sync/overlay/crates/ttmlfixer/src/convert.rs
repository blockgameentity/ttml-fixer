//! Map TTML Fixer backend results to limusic's `Lyrics` JSON shape.
//!
//! The output matches the serde contract of `src-tauri/src/lyrics.rs`
//! (`Lyrics` / `LyricLine` / `LyricWord`): snake_case fields, optional fields
//! simply omitted. limusic deserializes this with `serde_json::from_value`.

use serde_json::{json, Value};

use crate::client::{WireResult, WireWord};
use crate::ttml::{parse_ttml, Line};
use crate::{PROVIDER_ID, PROVIDER_NAME};

/// Gap (ms) and line length used when only flat word timings exist and no TTML
/// line grouping is available. Mirrors the backend's `group_by_gaps` baseline.
const FALLBACK_GAP_MS: u64 = 700;
const FALLBACK_MAX_WORDS: usize = 10;

/// A fully timed, word-level `Lyrics` document, or `None` when `lines` is empty.
pub fn lines_to_lyrics_json(lines: &[Line]) -> Option<Value> {
    if lines.is_empty() {
        return None;
    }
    let lines: Vec<Value> = lines
        .iter()
        .map(|line| {
            let words: Vec<Value> = line
                .words
                .iter()
                .map(|w| {
                    json!({
                        "text": w.text,
                        "start_ms": w.start_ms,
                        "end_ms": w.end_ms,
                    })
                })
                .collect();
            json!({
                "time_ms": line.begin_ms,
                "end_time_ms": line.end_ms,
                "text": line.text(),
                "words": words,
            })
        })
        .collect();
    Some(json!({
        "source": PROVIDER_NAME,
        "provider": PROVIDER_ID,
        "synced": true,
        "instrumental": false,
        "lines": lines,
        "pinned": false,
        "offset_ms": 0,
    }))
}

/// Convert a completed backend job into limusic lyrics JSON.
///
/// Prefers the rendered TTML (it carries the pipeline's line grouping); falls
/// back to grouping the flat word timings when no TTML is available. Returns
/// `None` when the job produced no usable words.
pub fn wire_to_lyrics_json(result: &WireResult) -> Option<Value> {
    if let Some(ttml) = result
        .ttml_content
        .as_deref()
        .filter(|t| !t.trim().is_empty())
    {
        if let Some(json) = lines_to_lyrics_json(&parse_ttml(ttml)) {
            return Some(json);
        }
    }
    lines_to_lyrics_json(&group_words_to_lines(&result.words))
}

/// Group flat word timings into lines at long pauses, with a hard line cap.
fn group_words_to_lines(words: &[WireWord]) -> Vec<Line> {
    let mut lines: Vec<Line> = Vec::new();
    for word in words {
        let start_new = match lines.last() {
            None => true,
            Some(last) => {
                let last_word = last.words.last().expect("lines are never empty");
                last.words.len() >= FALLBACK_MAX_WORDS
                    || word.start_ms.saturating_sub(last_word.end_ms) > FALLBACK_GAP_MS
            }
        };
        if start_new {
            lines.push(Line {
                begin_ms: word.start_ms,
                end_ms: word.end_ms,
                words: Vec::new(),
            });
        }
        let line = lines.last_mut().expect("just pushed");
        line.end_ms = line.end_ms.max(word.end_ms);
        line.words.push(crate::ttml::Word {
            text: word.word.clone(),
            start_ms: word.start_ms,
            end_ms: word.end_ms,
        });
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::{WireResult, WireWord};

    #[test]
    fn maps_lines_to_lyrics_json() {
        let lines = parse_ttml(
            r#"<p begin="520ms" end="780ms"><span begin="520ms" end="780ms">Hello</span></p>"#,
        );
        let json = lines_to_lyrics_json(&lines).unwrap();
        assert_eq!(json["provider"], "ttmlfixer");
        assert_eq!(json["source"], "TTML Fixer");
        assert_eq!(json["synced"], true);
        assert_eq!(json["pinned"], false);
        assert_eq!(json["offset_ms"], 0);
        let line = &json["lines"][0];
        assert_eq!(line["time_ms"], 520);
        assert_eq!(line["end_time_ms"], 780);
        assert_eq!(line["text"], "Hello");
        assert_eq!(line["words"][0]["text"], "Hello");
        assert_eq!(line["words"][0]["start_ms"], 520);
        // Optional fields are omitted, not null: limusic's serde skips them.
        assert!(line.get("translation").is_none());
    }

    #[test]
    fn empty_lines_yield_none() {
        assert!(lines_to_lyrics_json(&[]).is_none());
    }

    #[test]
    fn wire_result_prefers_ttml_and_falls_back_to_words() {
        let words = vec![
            WireWord {
                word: "one".into(),
                start_ms: 0,
                end_ms: 100,
                ..Default::default()
            },
            WireWord {
                word: "two".into(),
                start_ms: 900,
                end_ms: 1000,
                ..Default::default()
            },
        ];
        let with_ttml = WireResult {
            ttml_content: Some(
                r#"<p begin="5ms" end="9ms"><span begin="5ms" end="9ms">x</span></p>"#.into(),
            ),
            words: words.clone(),
            ..Default::default()
        };
        let json = wire_to_lyrics_json(&with_ttml).unwrap();
        assert_eq!(json["lines"][0]["text"], "x");

        let words_only = WireResult {
            ttml_content: None,
            words,
            ..Default::default()
        };
        let json = wire_to_lyrics_json(&words_only).unwrap();
        // 900ms gap > 700ms: two lines.
        assert_eq!(json["lines"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn grouping_respects_gap_and_word_cap() {
        let close: Vec<WireWord> = (0..12)
            .map(|i| WireWord {
                word: format!("w{i}"),
                start_ms: i * 100,
                end_ms: i * 100 + 50,
                ..Default::default()
            })
            .collect();
        let lines = group_words_to_lines(&close);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].words.len(), 10);
        assert_eq!(lines[1].words.len(), 2);
        assert_eq!(lines[0].begin_ms, 0);
        assert_eq!(lines[1].end_ms, 1150);
    }

    #[test]
    fn empty_wire_result_yields_none() {
        assert!(wire_to_lyrics_json(&WireResult::default()).is_none());
    }
}
